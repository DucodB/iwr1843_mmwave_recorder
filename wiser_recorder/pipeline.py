"""
End-to-end recording pipeline tying together PhaseSpace, CSI, and Webcam.

Creates the output directory, orchestrates processes, handles webcam capture,
post-processes outputs, and returns a summary.
"""

# pylint: disable=import-error

import logging
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any, Callable

from basler.camera_manager import manager as basler_mgr

# Optional hardware LED controller (esp_blinky) -- make import optional so
# the recorder can run without the module present.

try:  # pragma: no cover - optional dependency
    from esp_blinky import EspBlinky  # type: ignore

    _ESP_AVAILABLE = True
except Exception:  # pylint: disable=broad-except
    _ESP_AVAILABLE = False

    class EspBlinky:  # type: ignore
        """No-op fallback when esp_blinky is not installed.

        Provides the minimal context manager API used by the pipeline so code paths
        do not fail if the dependency is absent. All methods are silent.
        """

        def __init__(self, port: str | None = None) -> None:  # noqa: D401
            self.port = port

        def __enter__(self):  # noqa: D401
            """No-op enter."""
            return self

        def __exit__(self, *args):  # noqa: D401
            """No-op exit."""
            return False

        def sync(self, samples: int = 1):  # noqa: D401
            """No-op sync method."""
            return None

        def start_at(self, ts_ns: int):  # noqa: D401
            """No-op start method."""
            return None

        def stop(self):  # noqa: D401
            """No-op stop method."""
            return None


from planrec.config import load_active_site_config
from webcam.recorder import record_webcam

from .orchestrator import RecordingConfig, RecordingOrchestrator
from .postprocess import create_record_dir, summarize_record_dir, write_session_settings

logger = logging.getLogger(__name__)

# ----- LED scheduling (esp_blinky) configuration ----- #
# Set these Python variables to control LED sync without shell environment variables.
LED_ENABLE = True
LED_PORT = "/dev/ttyACM0"
LED_SAMPLES = 10
LED_MIN_DELTA_MS = 200


@dataclass
class PipelineResult:
    """Result of a recording pipeline run."""

    record_dir: Path | None
    cancelled: bool = False
    finished_early: bool = False


# Shared mutable state to avoid global rebinding
_state: dict[str, Any] = {
    "cancel": None,  # Event | None
    "orchestrator": None,  # RecordingOrchestrator | None
    "finish_flag": False,  # bool
}


def _start_led(start_s: int, duration_s: int, port: str, cancel_ev: Event) -> None:
    """Schedule LED on/off window using esp_blinky. No-op if unavailable."""
    if not _ESP_AVAILABLE or not port:
        return

    def _worker():
        try:
            with EspBlinky(port=port) as esp:
                try:
                    esp.sync(samples=max(1, int(LED_SAMPLES)))
                except (OSError, ValueError, RuntimeError) as se:
                    logger.info("LED: sync warning: %s", se)

                on_ns = int(start_s) * 1_000_000_000
                off_ns = on_ns + int(duration_s) * 1_000_000_000
                now_ns = time.time_ns()
                if on_ns <= now_ns + 50_000_000:
                    on_ns = now_ns + int(LED_MIN_DELTA_MS) * 1_000_000
                    off_ns = on_ns + int(duration_s) * 1_000_000_000

                if cancel_ev.is_set():
                    return

                logger.info(
                    "LED: scheduling ON at %d ns and OFF at %d ns on %s",
                    on_ns,
                    off_ns,
                    port,
                )
                esp.start_at(on_ns)
                stop_fn = getattr(esp, "stop_at", None)
                if callable(stop_fn):
                    stop_fn(off_ns)
                    while not cancel_ev.is_set() and time.time_ns() < off_ns:
                        time.sleep(0.05)
                else:
                    while not cancel_ev.is_set() and time.time_ns() < off_ns:
                        time.sleep(0.05)
                    try:
                        esp.stop()
                    except (OSError, ValueError, RuntimeError) as ee:
                        logger.info("LED: stop warning: %s", ee)
        except (OSError, ValueError, RuntimeError) as e:
            logger.info("LED: scheduler error: %s", e)

    threading.Thread(target=_worker, name="led-scheduler", daemon=True).start()


def _finalize_phone_outputs(phone_dir: Path) -> None:
    """Rename the largest phone MP4 and latest .txt to canonical names."""
    target_path = phone_dir / "video_phone.mp4"

    def _score(p: Path):
        try:
            st = p.stat()
            return (st.st_size, st.st_mtime)
        except OSError:
            return (0, 0.0)

    try:
        mp4s = [
            f for f in phone_dir.iterdir() if f.is_file() and f.suffix.lower() == ".mp4"
        ]
        if not mp4s:
            logger.info("PHONE: phone pull produced no MP4 files to rename")
            return
        candidates = [p for p in mp4s if p.name != "video_phone.mp4"] or mp4s
        src_path = max(candidates, key=_score)
        # If the chosen source is already the target but there's a bigger file, prefer that
        if src_path.name == "video_phone.mp4":
            bigger = max(
                (p for p in mp4s if p.name != "video_phone.mp4"),
                key=_score,
                default=None,
            )
            if bigger is not None and _score(bigger)[0] > _score(src_path)[0]:
                src_path = bigger
        if src_path.absolute() != target_path.absolute():
            if target_path.exists():
                target_path.unlink(missing_ok=True)
            src_path.rename(target_path)
            logger.info(
                "PHONE: phone MP4 renamed to %s (%d bytes)",
                target_path,
                _score(target_path)[0],
            )
        else:
            logger.info("PHONE: phone MP4 already at target name %s", target_path)

        txts = [
            f for f in phone_dir.iterdir() if f.is_file() and f.suffix.lower() == ".txt"
        ]
        if txts:
            cand_path = max(txts, key=lambda p: p.stat().st_mtime)
            new_ts = phone_dir / "video_phone.timestamps.txt"
            new_ts.unlink(missing_ok=True)
            cand_path.rename(new_ts)
            logger.info("PHONE: timestamps file set to %s", new_ts)
    except OSError as e:
        logger.info("PHONE: finalizing phone outputs encountered an error: %s", e)


def _phone_worker(target_start_time: int, duration: int, record_dir: Path) -> None:
    """Record from connected phone and save to record_dir."""
    phone_dir = Path(record_dir)
    effective_start_time = int(target_start_time) - 2
    start_epoch_us = int(effective_start_time) * 1_000_000
    remaining_s = max(0, effective_start_time - int(time.time()))
    logger.info(
        "PHONE: plan -> target_start_time=%s effective_start=%s remaining=%ss duration=%ss (+3s)",
        target_start_time,
        effective_start_time,
        remaining_s,
        int(duration) + 3,
    )

    pre_mp4_names = {
        f.name
        for f in phone_dir.iterdir()
        if f.is_file() and f.suffix.lower() == ".mp4"
    }
    try:
        from pcr.cli import pcr_main

        res = pcr_main(
            start_epoch_us,
            float(int(duration) + 3),
            lens="ultra-wide",
            no_audio=True,
            pull_to=phone_dir,
        )
    except ImportError:
        logger.info("PHONE: pcr.cli not installed, no phone stream available")
        res = None
    except SystemExit as se:
        logger.info("PHONE: phone CLI exited early (likely no device): %s", se)
        res = None
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as e:
        logger.info("PHONE: phone CLI raised error: %s", e)
        res = None

    success = False
    if isinstance(res, tuple) and len(res) == 3:
        try:
            success = bool(res[0])
        except (TypeError, ValueError, AttributeError):
            success = False
    elif isinstance(res, bool):
        success = res

    if not success:
        new_mp4s = [
            f
            for f in phone_dir.iterdir()
            if f.is_file()
            and f.suffix.lower() == ".mp4"
            and f.name not in pre_mp4_names
        ]
        if new_mp4s:
            success = True
            logger.info(
                "PHONE: detected newly pulled phone video(s): %s",
                ", ".join(sorted(n.name for n in new_mp4s)),
            )

    if success:
        _finalize_phone_outputs(phone_dir)
    else:
        logger.info(
            "PHONE: phone recording did not complete; skipping file finalization"
        )


def run_recording_pipeline(
    start_delay: int,
    duration: int,
    server_ip: str,
    profile: str | None = None,
    record_phasespace: bool = True,
    record_csi: bool = False,
    record_webcam_flag: bool = False,
    record_phone_flag: bool = False,
    start_time_override: int | None = None,
    led_enable: bool = True,
    led_port: str | None = None,
    save_parquet: bool = True,
    save_c3d: bool = True,
    save_csv: bool = False,
    person_label: int = 0,
    wifi_band: str | None = None,
    csi_receivers: list[str] | None = None,
    record_basler: bool = False,
    record_mmwave: bool = False,
    basler_cameras: list[int] | None = None,
    activities_recording_id: str | None = None,
    overwrite_session: bool = False,
    on_record_dir: Callable[[Path], None] | None = None,
) -> PipelineResult:
    """Run the full recording pipeline with the given parameters."""

    logger.info(
        "Running recording pipeline with parameters: (start_delay=%d, duration=%d, "
        "server_ip=%s, phasespace=%s, csi=%s, webcam=%s, phone=%s)",
        start_delay,
        duration,
        server_ip,
        record_phasespace,
        record_csi,
        record_webcam_flag,
        record_phone_flag,
    )

    # Create a new session folder under ./data/session_XX
    # If a recording_id from the activities schedule is selected, use it as the session number.
    session_number: int | None = None
    if activities_recording_id is not None:
        try:
            session_number = int(activities_recording_id)
        except (ValueError, TypeError):
            session_number = None
    record_dir = create_record_dir(session_number=session_number, overwrite=overwrite_session)
    if on_record_dir is not None:
        try:
            on_record_dir(record_dir)
        except Exception:  # pylint: disable=broad-except
            pass

    # Active recorder site config (settings/recorder_config.yaml), if selected.
    # It picks the mocap backend and supplies CSI device/channel settings.
    site_config_path, site_config = load_active_site_config()
    if site_config is not None:
        logger.info(
            "Using site config %s (site=%s, mocap=%s)",
            site_config_path,
            site_config.site,
            site_config.mocap.backend,
        )

    # Write a self-documenting settings snapshot for this session
    write_session_settings(
        record_dir,
        site=site_config.site if site_config is not None else None,
        mocap_backend=site_config.mocap.backend if site_config is not None else None,
        duration=duration,
        start_delay=start_delay,
        server_ip=server_ip,
        profile=profile,
        record_phasespace=record_phasespace,
        record_csi=record_csi,
        record_webcam=record_webcam_flag,
        record_phone=record_phone_flag,
        record_basler=record_basler,
        record_mmwave=record_mmwave,
        basler_cameras=basler_cameras,
        save_parquet=save_parquet,
        save_c3d=save_c3d,
        save_csv=save_csv,
        person_label=person_label,
        wifi_band=wifi_band,
        csi_receivers=csi_receivers,
        led_enable=led_enable,
        led_port=led_port,
    )

    # Compute the TX window (UI-provided) and scheduling windows for each modality
    now_int = int(time.time())
    if start_time_override is not None and int(start_time_override) > now_int:
        target_start_time = int(start_time_override)
    else:
        target_start_time = now_int + int(start_delay)
    # All modalities should start exactly at the TX start_time and run for the exact duration
    logger.info(
        "Recording target (TX) start_time %d (%s)",
        target_start_time,
        time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(target_start_time)),
    )

    # Create a cancel event for all workers
    cancel_event = Event()

    # Optionally schedule LED on/off with esp-blinky for the TX window only
    # LED indicates actual TX window, not the padded listening window
    if LED_ENABLE and led_enable:
        port = (
            (led_port or LED_PORT) if isinstance(led_port, (str, bytes)) else LED_PORT
        )
        _start_led(target_start_time, int(duration), port, cancel_event)

    # Configure orchestrator for CSI/PhaseSpace
    # - All modalities should start exactly at target_start_time and run for `duration`
    cfg = RecordingConfig(
        start_delay=start_delay,
        duration=int(duration),
        server_ip=server_ip,
        output_dir=record_dir,
        profile=profile,
        start_time_override=target_start_time,
        record_phasespace=record_phasespace,
        record_csi=record_csi,
        # No lead: start exactly at target start time
        phasespace_lead_s=0.0,
        save_parquet=bool(save_parquet),
        save_c3d=bool(save_c3d),
        save_csv=bool(save_csv),
        person_label=person_label,
        wifi_band=wifi_band,
        csi_receivers=csi_receivers,
        site_config=site_config,
        site_config_path=site_config_path,
    )
    orch = RecordingOrchestrator(cfg)

    # Wire globals and cancel controls
    _state["cancel"] = cancel_event
    _state["orchestrator"] = orch
    _state["finish_flag"] = False

    # Start webcam worker to record into session root with fixed names
    webcam_thread = None
    if record_webcam_flag:

        def _webcam_worker():
            try:
                logger.info("WEBCAM: webcam worker started")
                vf, tf = record_webcam(
                    output_dir=record_dir,
                    start_time=float(target_start_time),
                    duration=float(duration),
                    stop_event=cancel_event,
                )
                try:
                    new_vf = Path(record_dir) / "video_webcam.mp4"
                    if vf and vf.exists():
                        if new_vf.exists():
                            try:
                                new_vf.unlink()
                            except OSError:
                                pass
                        vf.replace(new_vf)
                    new_tf = Path(record_dir) / "video_webcam.timestamps.txt"
                    if tf and tf.exists():
                        if new_tf.exists():
                            try:
                                new_tf.unlink()
                            except OSError:
                                pass
                        tf.replace(new_tf)
                    logger.info(
                        "WEBCAM: recorded video=%s timestamps=%s", new_vf, new_tf
                    )
                except OSError as e:
                    logger.error("Failed to set webcam output names: %s", e)
            except (OSError, RuntimeError, ValueError) as e:
                logger.error("WEBCAM: recording failed: %s", e)

        webcam_thread = threading.Thread(target=_webcam_worker, daemon=True)
        webcam_thread.start()

    # Start phone worker to record into session root with fixed names
    phone_thread = None
    if record_phone_flag:
        phone_thread = threading.Thread(
            target=_phone_worker,
            args=(target_start_time, int(duration), record_dir),
            daemon=True,
        )
        phone_thread.start()

    # Start Basler camera worker
    basler_thread = None
    if record_basler:

        def _basler_worker():
            try:
                # start_stream() is already running (pre-warmed above); this is a no-op
                ok, err = basler_mgr.start_stream()
                if not ok:
                    logger.error("BASLER: failed to start stream: %s", err)
                    return
                # Start the encoders up to 3 s before the scheduled start so
                # NVENC is fully initialised and no frames are lost.  Frames
                # with a PTP timestamp before target_start_time are silently
                # discarded by each encoder (gate_us).
                gate_us = target_start_time * 1_000_000
                warmup_s = 3
                early_start = target_start_time - warmup_s
                now = time.time()
                if early_start > now:
                    time.sleep(early_start - now)
                ok, err = basler_mgr.start_recording(
                    record_dir, basler_cameras, start_gate_us=gate_us
                )
                if not ok:
                    logger.error("BASLER: failed to start recording: %s", err)
                    return
                end_time = (
                    target_start_time + duration + 0.2
                )  # +0.2 s buffer to capture full last frame
                while time.time() < end_time and not cancel_event.is_set():
                    time.sleep(0.1)
                basler_mgr.stop_recording()
                basler_mgr.wait_transcode(timeout=600)
                logger.info("BASLER: recording and transcode complete")
            except ImportError:
                logger.error("BASLER: pypylon not available, skipping")
            except Exception as e:  # noqa: BLE001
                logger.error("BASLER: worker raised: %s", e)

        basler_thread = threading.Thread(target=_basler_worker, daemon=True)
        basler_thread.start()

    mmwave_thread = None
    if record_mmwave:
        def _mmwave_worker():
            radar_dir = (
                Path(__file__).resolve().parents[3]
                / "mmwave-capture"
                / "iwr1843_mmwave_recorder"
            )
            try:
                subprocess.run(
                    [
                        sys.executable,
                        str(radar_dir / "record_radar.py"),
                        "--config",
                        str(radar_dir / "radar_config.toml"),
                        "--out-dir",
                        str(record_dir/"mmwave"),
                        "--duration",
                        str(duration),
                        "--start-us",
                        str(target_start_time * 1_000_000),
                    ],
                    cwd=radar_dir,
                    check=True,
                )
            except (OSError, subprocess.CalledProcessError):
                logger.exception("MMWAVE: recording failed")

        mmwave_thread = threading.Thread(target=_mmwave_worker, daemon=True)
        mmwave_thread.start()

    # Start orchestrator after triggering phone/webcam workers
    start_time = orch.start_all()
    logger.info("Recording orchestrator started with start_time %s", start_time)

    # Wait for completion
    if cancel_event.is_set():
        try:
            orch_ref = _state.get("orchestrator")
            if orch_ref is not None:
                assert isinstance(orch_ref, RecordingOrchestrator)
                orch_ref.terminate_all()
        except (RuntimeError, AttributeError):
            pass
        end = time.time() + 3.0
        while time.time() < end:
            try:
                orch_ref = _state.get("orchestrator")
                threads = (
                    list(getattr(orch_ref, "threads", {}).values()) if orch_ref else []
                )
                procs = (
                    list(getattr(orch_ref, "processes", {}).values())
                    if orch_ref
                    else []
                )
                if all((t is None) or (not t.is_alive()) for t in threads) and all(
                    (pr is None) or (pr.poll() is not None) for pr in procs
                ):
                    break
            except (RuntimeError, AttributeError):
                break
            time.sleep(0.1)
    else:
        orch.wait_all()

    # Ensure threads finish
    if cancel_event.is_set():
        if webcam_thread is not None:
            webcam_thread.join(timeout=2.0)
            if webcam_thread.is_alive():
                logger.info(
                    "WEBCAM: webcam thread still exiting after timeout; continuing cleanup"
                )
        if phone_thread is not None:
            phone_thread.join(timeout=5.0)
            if phone_thread.is_alive():
                logger.info(
                    "PHONE: phone thread still exiting after timeout; continuing cleanup"
                )
        if basler_thread is not None:
            basler_thread.join(timeout=5.0)
            if basler_thread.is_alive():
                logger.info(
                    "BASLER: basler thread still exiting after timeout; continuing cleanup"
                )
    else:
        if webcam_thread is not None:
            logger.info("WEBCAM: waiting for webcam thread to finish")
            webcam_thread.join()
        if phone_thread is not None:
            logger.info(
                "PHONE: waiting up to 60s for phone thread to finish and finalize outputs"
            )
            phone_thread.join(timeout=60.0)
            if phone_thread.is_alive():
                logger.info(
                    "PHONE: phone thread still running after 60s; "
                    "proceeding with pipeline completion"
                )
        if basler_thread is not None:
            logger.info("BASLER: waiting up to 620s for basler thread to finish")
            basler_thread.join(timeout=620)
            if basler_thread.is_alive():
                logger.info(
                    "BASLER: basler thread still running after 620s; continuing"
                )
        if mmwave_thread is not None:
            logger.info("MMWAVE: waiting for radar recording to finish")
            mmwave_thread.join()

    # Track end-state for the caller
    cancelled_flag = False
    finished_flag = False

    if cancel_event.is_set():
        if bool(_state.get("finish_flag")):
            logger.info("Recording finished early by user; preserving partial data")
            logger.info("%s", summarize_record_dir(record_dir))
            finished_flag = True
        else:
            logger.info("Recording cancelled; removing record directory")
            try:
                if Path(record_dir).is_dir():
                    shutil.rmtree(record_dir, ignore_errors=True)
            except OSError as e:
                logger.info("Cleanup after cancellation encountered an error: %s", e)
            cancelled_flag = True
    else:
        logger.info(
            "Recording summary: %s",
            summarize_record_dir(
                record_dir,
                record_phasespace=record_phasespace,
                record_csi=record_csi,
                record_webcam=record_webcam_flag,
                record_phone=record_phone_flag,
                record_basler=record_basler,
            ),
        )

    _state["cancel"] = None
    _state["orchestrator"] = None
    record_dir_ret = None if cancelled_flag else record_dir
    _state["finish_flag"] = False
    return PipelineResult(
        record_dir=record_dir_ret,
        cancelled=cancelled_flag,
        finished_early=finished_flag,
    )


def cancel_running() -> bool:
    """Signal the currently running pipeline to cancel and terminate processes."""
    did_cancel = False
    cancel_ev = _state.get("cancel")
    if isinstance(cancel_ev, Event):
        cancel_ev.set()
        _state["finish_flag"] = False
        did_cancel = True
    orch_ref = _state.get("orchestrator")
    if isinstance(orch_ref, RecordingOrchestrator):
        try:
            orch_ref.terminate_all()
        except (RuntimeError, AttributeError):
            pass
    return did_cancel


def finish_running() -> bool:
    """Signal the running pipeline to finish early and preserve partial data."""
    did_signal = False
    cancel_ev = _state.get("cancel")
    if isinstance(cancel_ev, Event):
        _state["finish_flag"] = True
        cancel_ev.set()
        did_signal = True
    orch_ref = _state.get("orchestrator")
    if isinstance(orch_ref, RecordingOrchestrator):
        try:
            orch_ref.terminate_all()
        except (RuntimeError, AttributeError):
            pass
    return did_signal
