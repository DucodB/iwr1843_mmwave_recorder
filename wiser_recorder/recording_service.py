"""Background recording service managing lifecycle, status, and cancellation."""
# pylint: disable=import-error

import csv
import json
import logging
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from basler.camera_manager import manager as basler_mgr
from phasespace import stream_manager as ps_stream_manager
from planrec.config import MOCAP_PHASESPACE, load_active_site_config
from recording.integrity import (
    csi_counts_by_receiver,
    csi_success,
    mocap_missing_by_marker,
    phone_video_success,
    summarize_missing,
)
from recording.pipeline import cancel_running, finish_running, run_recording_pipeline
from recording.postprocess import (
    TIMESTAMP_INTEGRITY_THRESHOLD_S,
    compute_timestamp_integrity_diff_s,
    detect_size_anomalies_vs_previous,
)
from server.settings import get as get_setting

logger = logging.getLogger(__name__)


class _RecordingLogHandler(logging.Handler):
    """A logging handler that forwards log messages into the current Recording.output list.

    This enables the web UI to display live logs during running/processing phases.
    """

    def __init__(
        self, svc: "RecordingService", rec_id: str, level: int = logging.INFO
    ) -> None:
        super().__init__(level=level)
        self._svc = svc
        self._rec_id = rec_id
        # Avoid echoing very noisy or irrelevant sources
        self._deny_prefixes = (
            "werkzeug",
            "urllib3",
            "PIL",
            "matplotlib",
        )

    def emit(self, record: logging.LogRecord) -> None:
        try:
            name = record.name or ""
            for pref in self._deny_prefixes:
                if name.startswith(pref):
                    return
            msg = self.format(record) if self.formatter else record.getMessage()
            # Prefix with level for readability
            line = f"{record.levelname}: {msg}"
            rec = self._svc.active_recordings.get(self._rec_id)
            if rec is not None and isinstance(rec.output, list):
                rec.output.append(line)
                if record.levelno >= logging.ERROR and isinstance(rec.errors, list):
                    rec.errors.append(line)
        except Exception:  # pylint: disable=broad-except
            return


def _dedupe_console_handlers() -> None:
    """Remove duplicate console StreamHandlers on the root logger.

    Prefer keeping our colored handler (marked with _wise_colored) if present,
    otherwise keep only a single console StreamHandler and remove the rest.
    """
    try:
        root = logging.getLogger()
        colored = None
        others: list[logging.Handler] = []
        for h in list(root.handlers):
            is_stream = isinstance(h, logging.StreamHandler)
            stream_obj = getattr(h, "stream", None)
            is_console = stream_obj is sys.stderr or stream_obj is sys.stdout
            if is_stream and is_console:
                if getattr(h, "_wise_colored", False):
                    colored = h
                else:
                    others.append(h)
        if colored is not None:
            for h in others:
                try:
                    root.removeHandler(h)
                except Exception:  # pylint: disable=broad-except
                    pass
        else:
            for h in others[1:]:
                try:
                    root.removeHandler(h)
                except Exception:  # pylint: disable=broad-except
                    pass
    except Exception:  # pylint: disable=broad-except
        pass


def extract_newest_recording(output_dir: Path) -> None:
    """Extract the newest recording from CSI data in output_dir, if present."""
    meta_path = output_dir / "meta.parquet"
    csi_path = output_dir / "csi.parquet"
    if not (meta_path.exists() and csi_path.exists()):
        raise FileNotFoundError("meta.parquet or csi.parquet not found")
    meta_df = pl.read_parquet(meta_path)
    if meta_df.is_empty():
        raise ValueError("meta.parquet is empty")
    newest_meta_id = meta_df[-1]["meta_id"][0]
    csi_df = pl.read_parquet(csi_path)
    newest_csi = csi_df.filter(pl.col("meta_id") == newest_meta_id)
    if newest_csi.is_empty():
        raise ValueError(f"No CSI data for meta_id {newest_meta_id}")
    newest_csi.write_parquet(csi_path)
    meta_df.filter(pl.col("meta_id") == newest_meta_id).write_parquet(meta_path)


@dataclass
class Recording:
    """Tracks state and output of a single recording session."""

    status: str
    start_time: float
    start_delay: int
    duration: int
    profile: str
    server_ip: str
    record_phasespace: bool = True
    record_csi: bool = False
    record_webcam: bool = False
    record_phone: bool = False
    enable_led: bool = True
    process: threading.Thread | None = None
    output: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    output_dir: Path | None = None
    live_output_dir: Path | None = None  # set as soon as session folder is created
    processing_started_at: float | None = None
    extra: dict | None = None
    # Integrity result fields for UI consumption
    integrity_ok: bool | None = None
    integrity_summary: str | None = None
    timestamp_integrity_ok: bool | None = None
    timestamp_integrity_diff_s: float | None = None
    timestamp_integrity_summary: str | None = None


class RecordingService:
    """Manages multiple recordings and their statuses."""

    def __init__(self) -> None:
        self.active_recordings: dict[str, Recording] = {}
        self._log_handler: _RecordingLogHandler | None = None

    def _emit_final_size_warnings(self, rec: Recording) -> None:
        if rec.output_dir is None:
            return

        threshold = float(get_setting("recording_size_warning_threshold_pct", 5.0))
        warnings = detect_size_anomalies_vs_previous(
            rec.output_dir,
            threshold_pct=threshold,
        )
        if not warnings:
            return

        header = (
            "WARNING: recording file-size anomaly detected "
            f"(>= {threshold:.1f}% difference vs previous session)"
        )
        rec.output.append(header)
        logger.error(header)
        for line in warnings:
            msg = f"WARNING: {line}"
            rec.output.append(msg)
            logger.error(msg)

        require_ack = bool(get_setting("require_size_warning_ack", False))
        if not require_ack:
            return

        if sys.stdin is not None and sys.stdin.isatty():
            prompt = (
                "ACTION REQUIRED: Verify file-size anomalies. "
                "Press ENTER to acknowledge and continue..."
            )
            rec.output.append(prompt)
            logger.error(prompt)
            try:
                input(
                    "\n[ACTION REQUIRED] Verify recording size anomalies and press ENTER to continue: "
                )
                ack = "Operator acknowledged file-size anomalies"
                rec.output.append(ack)
                logger.info(ack)
            except (EOFError, OSError):
                fail = "WARNING: Unable to read terminal acknowledgement input"
                rec.output.append(fail)
                logger.error(fail)
        else:
            msg = (
                "WARNING: require_size_warning_ack enabled, "
                "but terminal is non-interactive; skipping acknowledgement pause"
            )
            rec.output.append(msg)
            logger.error(msg)

    # Index to track incremental output per recording for status streaming

    def start_recording(
        self,
        start_delay: int,
        duration: int,
        profile: str,
        server_ip: str,
        record_phasespace: bool = True,
        record_csi: bool = False,
        record_webcam: bool = False,
        record_phone: bool = False,
        enable_led: bool = True,
        extra: dict | None = None,
    ) -> tuple[str, int]:
        """Start a new recording with the given settings, returning (recording_id, effective_start_delay)."""
        recording_id = str(uuid.uuid4())

        # Create Recording object early so we can append messages to output
        self.active_recordings[recording_id] = Recording(
            status="starting",
            start_time=time.time(),
            start_delay=start_delay,  # Will be updated if stream needs auto-start
            duration=duration,
            profile=profile,
            server_ip=server_ip,
            record_phasespace=record_phasespace,
            record_csi=record_csi,
            record_webcam=record_webcam,
            record_phone=record_phone,
            enable_led=enable_led,
            extra=extra or {},
        )

        # The active site config may use a non-PhaseSpace mocap backend
        # (e.g. Vicon at TU Darmstadt) — then no local stream is needed.
        _, _site_cfg = load_active_site_config()
        mocap_backend = (
            _site_cfg.mocap.backend if _site_cfg is not None else MOCAP_PHASESPACE
        )
        if record_phasespace and mocap_backend != MOCAP_PHASESPACE:
            msg = f"Mocap backend '{mocap_backend}' active — skipping PhaseSpace stream"
            logger.info(msg)
            self.active_recordings[recording_id].output.append(msg)

        # Auto-start PhaseSpace stream if needed, adding 10s to start_delay
        stream_init_delay = 0
        if record_phasespace and mocap_backend == MOCAP_PHASESPACE:
            if not ps_stream_manager.is_streaming():
                msg = "PhaseSpace stream not running, auto-starting and adding 5s to countdown for initialization..."
                logger.info(
                    "PHASESPACE: Stream not running, auto-starting and adding 5s to start delay"
                )
                self.active_recordings[recording_id].output.append(msg)

                stream_started = ps_stream_manager.start_stream(
                    device=server_ip,
                    profile=profile,
                    out_dir=None,
                )
                if stream_started:
                    stream_init_delay = 5
                    success_msg = "PhaseSpace stream started successfully, +5s added to countdown for initialization"
                    logger.info(
                        "PHASESPACE: Stream auto-started, added 5s initialization time to start delay"
                    )
                    self.active_recordings[recording_id].output.append(success_msg)
                else:
                    fail_msg = "WARNING: Failed to auto-start PhaseSpace stream, recording may fail"
                    logger.warning(
                        "PHASESPACE: Failed to auto-start stream, recording may fail"
                    )
                    self.active_recordings[recording_id].output.append(fail_msg)

        # Add stream initialization time to start_delay
        effective_start_delay = int(start_delay) + stream_init_delay

        # Auto-start Basler stream if needed, adding elapsed probe time to start_delay
        record_basler = bool((extra or {}).get("record_basler", False))
        if record_basler:
            try:
                state = basler_mgr.get_status()["state"]
                # Wait up to 30 s if a connection is already in progress
                if state == "connecting":
                    logger.info("BASLER: cameras are connecting, waiting up to 30s…")
                    self.active_recordings[recording_id].output.append(
                        "Basler cameras connecting, waiting…"
                    )
                    _wait_start = time.time()
                    while state == "connecting" and time.time() - _wait_start < 30:
                        time.sleep(0.5)
                        state = basler_mgr.get_status()["state"]
                    if state == "connecting":
                        logger.warning(
                            "BASLER: cameras still connecting after 30s, proceeding"
                        )
                    else:
                        elapsed_wait = int(time.time() - _wait_start) + 1
                        effective_start_delay += elapsed_wait
                        logger.info(
                            "BASLER: connected in %ds, added to countdown", elapsed_wait
                        )
                if state == "disconnected":
                    msg = "Basler cameras not streaming, connecting now (added to countdown)…"
                    logger.info(
                        "BASLER: not streaming, auto-starting stream before countdown"
                    )
                    self.active_recordings[recording_id].output.append(msg)
                    t0 = time.time()
                    ok, err = basler_mgr.start_stream()
                    elapsed = int(time.time() - t0) + 1  # round up
                    if ok:
                        effective_start_delay += elapsed
                        logger.info(
                            "BASLER: stream started in %ds, added to countdown", elapsed
                        )
                        self.active_recordings[recording_id].output.append(
                            f"Basler stream started in {elapsed}s, +{elapsed}s added to countdown"
                        )
                    else:
                        logger.warning("BASLER: failed to start stream: %s", err)
                        self.active_recordings[recording_id].output.append(
                            f"WARNING: Basler stream failed to start: {err}"
                        )
            except Exception as _be:  # pylint: disable=broad-except
                logger.warning("BASLER: auto-start error: %s", _be)

        # Update the recording with effective start delay
        self.active_recordings[recording_id].start_delay = effective_start_delay

        # Compute target start time immediately so backends can align even while the UI counts down
        start_time_override = int(time.time()) + effective_start_delay
        # Log the flags early so the UI can confirm webcam intent
        flags_msg = (
            f"Start recording flags phasespace={record_phasespace} csi={record_csi} "
            f"webcam={record_webcam} phone={record_phone} led={enable_led} "
            f"start_time_override={start_time_override}"
        )
        try:
            logger.info(flags_msg)
        except ValueError:
            pass
        self.active_recordings[recording_id].output.append(flags_msg)

        # Attach a temporary root logger handler to stream logs into this recording
        try:
            if self._log_handler is not None:
                try:
                    logging.getLogger().removeHandler(self._log_handler)
                except Exception:  # pylint: disable=broad-except
                    pass
                self._log_handler = None
            h = _RecordingLogHandler(self, recording_id, level=logging.INFO)
            # Lightweight formatter (timestamp kept implicit by UI timeline)
            h.setFormatter(logging.Formatter("%(name)s - %(message)s"))
            logging.getLogger().addHandler(h)
            self._log_handler = h
            # After attaching our handler, dedupe console handlers to avoid duplicates
            _dedupe_console_handlers()
        except Exception:  # pylint: disable=broad-except
            self._log_handler = None

        t = threading.Thread(
            target=self._run_recording,
            args=(recording_id, start_time_override),
            daemon=True,
        )

        # Store the worker thread so status can detect completion immediately
        self.active_recordings[recording_id].process = t
        t.start()
        return recording_id, effective_start_delay

    def has_blocking_activity(self) -> str | None:
        """Return the recording_id of a recording that blocks starting a new one, if any."""
        for rid, rec in self.active_recordings.items():
            if rec.status in {"starting", "running", "processing", "cancelling"}:
                return rid
        return None

    def _run_recording(
        self,
        recording_id: str,
        start_time_override: int | None = None,
    ) -> None:
        rec = self.active_recordings[recording_id]
        rec.status = "running"
        # Just before starting pipeline work, dedupe console handlers again in case
        # libraries added new ones during import time.
        _dedupe_console_handlers()
        try:
            extra = rec.extra or {}
            led_port = extra.get("led_port") if isinstance(extra, dict) else None
            person_label = (
                extra.get("person_label", 0) if isinstance(extra, dict) else 0
            )
            wifi_band = extra.get("wifi_band") if isinstance(extra, dict) else None
            csi_receivers = (
                extra.get("csi_receivers") if isinstance(extra, dict) else None
            )
            record_basler = (
                extra.get("record_basler", False) if isinstance(extra, dict) else False
            )
            record_mmwave = (
                extra.get("record_mmwave", False) if isinstance(extra, dict) else False
            )
            basler_cameras = (
                extra.get("basler_cameras") if isinstance(extra, dict) else None
            )
            save_parquet = (
                extra.get("save_parquet", True) if isinstance(extra, dict) else True
            )
            save_c3d = extra.get("save_c3d", True) if isinstance(extra, dict) else True
            save_csv = (
                extra.get("save_csv", False) if isinstance(extra, dict) else False
            )
            # led_strength was previously used for ESP LED intensity; ESP now treats LED as binary on/off.
            # If present, ignore it (PhaseSpace LED brightness controlled separately via /api/phasespace/led-power).
            activities_recording_id = (
                extra.get("activities_recording_id")
                if isinstance(extra, dict)
                else None
            )
            overwrite_session = bool(
                extra.get("overwrite_session", False) if isinstance(extra, dict) else False
            )
            def _on_record_dir(path: Path) -> None:
                rec.live_output_dir = path

            result = run_recording_pipeline(
                rec.start_delay,
                rec.duration,
                rec.server_ip,
                rec.profile if rec.record_phasespace else None,
                rec.record_phasespace,
                rec.record_csi,
                rec.record_webcam,
                rec.record_phone,
                start_time_override,
                rec.enable_led,
                led_port=led_port,
                person_label=person_label,
                wifi_band=wifi_band,
                csi_receivers=csi_receivers,
                record_basler=record_basler,
                record_mmwave=record_mmwave,
                basler_cameras=basler_cameras,
                save_parquet=save_parquet,
                save_c3d=save_c3d,
                save_csv=save_csv,
                activities_recording_id=activities_recording_id,
                overwrite_session=overwrite_session,
                on_record_dir=_on_record_dir,
            )
            rec.output_dir = result.record_dir

            # If cancelled: skip any post-processing and ensure folder removed
            if result.cancelled:
                rec.status = "cancelled"
                rec.output.append(
                    "Recording cancelled; no processing performed; folder removed"
                )
                rec.output_dir = None
                return

            # Surface the Vicon capture id (vicon backend) so the operator can
            # match the Nexus exports to this session folder later.
            if rec.output_dir is not None:
                _vc_path = rec.output_dir / "vicon_capture.json"
                if _vc_path.exists():
                    try:
                        _vc_id = json.loads(_vc_path.read_text()).get("capture_id")
                        _vc_msg = (
                            f"Vicon capture id: {_vc_id} — copy the Nexus exports "
                            f"into {rec.output_dir} afterwards"
                        )
                        rec.output.append(_vc_msg)
                        logger.info(_vc_msg)
                    except (OSError, ValueError):
                        pass

            # Write activities CSV for this recording (if activities panel was active)
            if activities_recording_id and rec.output_dir is not None:
                _activities_recording_id = activities_recording_id
                try:
                    _acts_person = (
                        extra.get("activities_person_name")
                        if isinstance(extra, dict)
                        else None
                    )
                    _settings_dir = Path.cwd() / "settings"
                    _acts_src = (
                        _settings_dir / f"recording_activities_{_acts_person}.csv"
                        if _acts_person
                        else _settings_dir / "recording_activities.csv"
                    )
                    if not _acts_src.exists():
                        _acts_src = _settings_dir / "recording_activities.csv"
                    if _acts_src.exists():
                        _rows_out: list[dict] = []
                        with _acts_src.open("r", encoding="utf-8") as _f:
                            for _row in csv.DictReader(_f):
                                try:
                                    if str(_row.get("recording_id", "")) == str(
                                        _activities_recording_id
                                    ):
                                        _rows_out.append(
                                            {
                                                "segment_index": int(
                                                    _row.get("segment_index", 0)
                                                ),
                                                "activity_id": int(
                                                    _row.get("activity_id", 0)
                                                ),
                                                "activity_name": str(
                                                    _row.get("activity_name", "")
                                                ).strip(),
                                                "duration_seconds": int(
                                                    _row.get("duration_seconds", 0)
                                                ),
                                            }
                                        )
                                except (TypeError, ValueError):
                                    continue
                        if _rows_out:
                            _rows_out.sort(key=lambda r: r["segment_index"])
                            _out_csv = rec.output_dir / "session_activities.csv"
                            with _out_csv.open(
                                "w", newline="", encoding="utf-8"
                            ) as _cf:
                                _w = csv.DictWriter(
                                    _cf,
                                    fieldnames=[
                                        "segment_index",
                                        "activity_id",
                                        "activity_name",
                                        "duration_seconds",
                                    ],
                                )
                                _w.writeheader()
                                _w.writerows(_rows_out)
                            logger.info(
                                "Wrote session_activities.csv with %d rows to %s",
                                len(_rows_out),
                                rec.output_dir,
                            )
                except Exception as _ae:  # pylint: disable=broad-except
                    logger.warning("Failed to write session_activities.csv: %s", _ae)

            # If finished early: preserve data and allow light post-processing
            if result.finished_early:
                # Keep full CSI/meta as copied into the session folder
                rec.output.append("Skipped webcam frame extraction (video stored only)")
                # Integrity: PhaseSpace marker visibility, then CSI presence
                try:
                    threshold = float(get_setting("marker_missing_threshold_pct", 40.0))
                    any_marker_issue = False
                    offenders_count = 0
                    total_markers = 0
                    fail_fraction_pct = float(
                        get_setting("marker_failure_fraction_threshold_pct", 20.0)
                    )
                    if rec.output_dir is not None:
                        pq = rec.output_dir / "markers.parquet"
                        if pq.exists() and pq.stat().st_size >= 12:
                            pct_map = mocap_missing_by_marker(pq)
                            offenders = summarize_missing(pct_map, threshold)
                            total_markers = len(pct_map)
                            offenders_count = len(offenders)
                            offenders_pct = (
                                (offenders_count / total_markers) * 100.0
                                if total_markers > 0
                                else 0.0
                            )
                            fail_fraction_pct = float(
                                get_setting(
                                    "marker_failure_fraction_threshold_pct", 20.0
                                )
                            )
                            any_marker_issue = (
                                total_markers > 0 and offenders_pct >= fail_fraction_pct
                            )
                            if offenders:
                                rec.output.append(
                                    f"Integrity: markers above missing threshold {threshold:.1f}%:"
                                )
                                rec.output.extend(offenders)
                                summary = (
                                    f"Markers exceeding threshold: {offenders_count}/{total_markers} "
                                    f"({offenders_pct:.1f}%) vs fail if >= {fail_fraction_pct:.1f}%"
                                )
                                rec.output.append(summary)
                                (logger.error if any_marker_issue else logger.info)(
                                    summary
                                )
                                for line in offenders:
                                    logger.error(line)
                            else:
                                msg = f"Integrity: no markers exceeded missing threshold {threshold:.1f}%"
                                rec.output.append(msg)
                                logger.info(msg)
                        elif (
                            rec.output_dir is not None
                            and (rec.output_dir / "markers.parquet").exists()
                        ):
                            # File exists but is too small/corrupt
                            any_marker_issue = True
                            msg = "Integrity: markers.parquet file is invalid or empty (PhaseSpace recording likely failed)"
                            rec.output.append(msg)
                            logger.error(msg)
                        else:
                            any_marker_issue = False
                    else:
                        any_marker_issue = False
                    # CSI check (only if CSI recording was enabled)
                    csi_ok = False
                    csi_msg = "CSI check skipped"
                    if rec.record_csi and rec.output_dir is not None:
                        csi_ok, csi_msg = csi_success(rec.output_dir)
                        # Print per-device counts just above the summary if available
                        counts = csi_counts_by_receiver(rec.output_dir)
                        if counts:
                            for name, cnt in counts:
                                line = f"CSI: {name} captured {cnt}"
                                rec.output.append(line)
                                logger.info(line)
                        rec.output.append(csi_msg)
                        logger.info(csi_msg)
                    # Phone video check (only if selected)
                    phone_ok = True
                    phone_msg = "PHONE check skipped"
                    if rec.record_phone and rec.output_dir is not None:
                        phone_ok, phone_msg = phone_video_success(
                            rec.output_dir, rec.duration
                        )
                        rec.output.append(phone_msg)
                        (logger.info if phone_ok else logger.error)(phone_msg)
                    # Failure reason
                    reasons1: list[str] = []
                    if any_marker_issue:
                        reasons1.append(
                            f"markers: {offenders_count}/{total_markers} above {threshold:.1f}% (>= {fail_fraction_pct:.1f}% of markers)"
                        )
                    if rec.record_csi and not csi_ok:
                        reasons1.append("CSI missing")
                        if any(
                            "Connection refused" in line or "Couldn't connect" in line
                            for line in rec.output
                        ):
                            reasons1.append(
                                "Hint: CSI receiver(s) unreachable — is start.sh running on the sdr-host?"
                            )
                    if rec.record_phone and not phone_ok:
                        reasons1.append("phone video missing/short")
                    overall_ok1 = len(reasons1) == 0
                    summary_line1 = (
                        "Integrity: recording SUCCESS"
                        if overall_ok1
                        else f"Integrity: recording FAILED ({', '.join(reasons1)})"
                    )
                    rec.output.append(summary_line1)
                    rec.integrity_ok = bool(overall_ok1)
                    rec.integrity_summary = summary_line1
                    (logger.info if overall_ok1 else logger.error)(summary_line1)
                    if overall_ok1:
                        logger.info("")
                except (OSError, ValueError, RuntimeError) as e:
                    rec.output.append(f"Integrity check error: {e}")
                try:
                    if rec.output_dir is not None:
                        ts_result = compute_timestamp_integrity_diff_s(rec.output_dir)
                    else:
                        ts_result = None
                    if ts_result is not None:
                        diff_s = ts_result
                        ts_ok = diff_s <= TIMESTAMP_INTEGRITY_THRESHOLD_S
                        ts_summary = (
                            "Timestamp integrity: "
                            f"drift = {diff_s:.6f} s "
                            f"(threshold = {TIMESTAMP_INTEGRITY_THRESHOLD_S:.3f} s)"
                        )
                        rec.timestamp_integrity_ok = bool(ts_ok)
                        rec.timestamp_integrity_diff_s = float(diff_s)
                        rec.timestamp_integrity_summary = ts_summary
                        if not ts_ok:
                            rec.output.append(ts_summary)
                        (logger.info if ts_ok else logger.error)(ts_summary)
                except (OSError, ValueError, RuntimeError) as e:
                    rec.output.append(f"Timestamp integrity check error: {e}")
                self._emit_final_size_warnings(rec)
                rec.status = "completed"
                rec.processing_started_at = None
                return

            # Normal completion
            rec.output.append("Skipped webcam frame extraction (video stored only)")
            # Integrity: PhaseSpace marker visibility, then CSI presence
            try:
                threshold = float(get_setting("marker_missing_threshold_pct", 40.0))
                any_marker_issue = False
                offenders_count = 0
                total_markers = 0
                fail_fraction_pct = float(
                    get_setting("marker_failure_fraction_threshold_pct", 20.0)
                )
                if rec.output_dir is not None:
                    pq = rec.output_dir / "markers.parquet"
                    if pq.exists() and pq.stat().st_size >= 12:
                        pct_map = mocap_missing_by_marker(pq)
                        offenders = summarize_missing(pct_map, threshold)
                        total_markers = len(pct_map)
                        offenders_count = len(offenders)
                        offenders_pct = (
                            (offenders_count / total_markers) * 100.0
                            if total_markers > 0
                            else 0.0
                        )
                        fail_fraction_pct = float(
                            get_setting("marker_failure_fraction_threshold_pct", 20.0)
                        )
                        any_marker_issue = (
                            total_markers > 0 and offenders_pct >= fail_fraction_pct
                        )
                        if offenders:
                            rec.output.append(
                                f"Integrity: markers above missing threshold {threshold:.1f}%:"
                            )
                            rec.output.extend(offenders)
                            summary = (
                                f"Markers exceeding threshold: {offenders_count}/{total_markers} "
                                f"({offenders_pct:.1f}%) vs fail if >= {fail_fraction_pct:.1f}%"
                            )
                            rec.output.append(summary)
                            (logger.error if any_marker_issue else logger.info)(summary)
                            # Log offenders to terminal (already logged via rec.output for UI)
                            for line in offenders:
                                logger.error(line)
                        else:
                            msg = f"Integrity: no markers exceeded missing threshold {threshold:.1f}%"
                            rec.output.append(msg)
                            logger.info(msg)
                    elif (
                        rec.output_dir is not None
                        and (rec.output_dir / "markers.parquet").exists()
                    ):
                        # File exists but is too small/corrupt
                        any_marker_issue = True
                        msg = "Integrity: markers.parquet file is invalid or empty (PhaseSpace recording likely failed)"
                        rec.output.append(msg)
                        logger.error(msg)
                    else:
                        any_marker_issue = False
                else:
                    any_marker_issue = False
                # CSI check (only if CSI recording was enabled)
                csi_ok = False
                csi_msg = "CSI check skipped"
                if rec.record_csi and rec.output_dir is not None:
                    csi_ok, csi_msg = csi_success(rec.output_dir)
                    counts = csi_counts_by_receiver(rec.output_dir)
                    if counts:
                        for name, cnt in counts:
                            line = f"CSI: {name} captured {cnt}"
                            rec.output.append(line)
                            logger.info(line)
                    rec.output.append(csi_msg)
                    logger.info(csi_msg)
                # Phone video check (only if selected)
                phone_ok = True
                phone_msg = "PHONE check skipped"
                if rec.record_phone and rec.output_dir is not None:
                    phone_ok, phone_msg = phone_video_success(
                        rec.output_dir, rec.duration
                    )
                    rec.output.append(phone_msg)
                    (logger.info if phone_ok else logger.error)(phone_msg)
                reasons: list[str] = []
                if any_marker_issue:
                    reasons.append(
                        f"markers: {offenders_count}/{total_markers} above {threshold:.1f}% (>= "
                        f"{fail_fraction_pct:.1f}% of markers)"
                    )
                if rec.record_csi and not csi_ok:
                    reasons.append("CSI missing")
                    if any(
                        "Connection refused" in line or "Couldn't connect" in line
                        for line in rec.output
                    ):
                        reasons.append(
                            "Hint: CSI receiver(s) unreachable — is start.sh running on the sdr-host?"
                        )
                if rec.record_phone and not phone_ok:
                    reasons.append("phone video missing/short")
                overall_ok = len(reasons) == 0
                summary_line = (
                    "Integrity: recording SUCCESS"
                    if overall_ok
                    else f"Integrity: recording FAILED ({', '.join(reasons)})"
                )
                rec.output.append(summary_line)
                rec.integrity_ok = bool(overall_ok)
                rec.integrity_summary = summary_line
                (logger.info if overall_ok else logger.error)(summary_line)
                if overall_ok:
                    logger.info("")
            except (OSError, ValueError, RuntimeError) as e:
                rec.output.append(f"Integrity check error: {e}")
            try:
                if rec.output_dir is not None:
                    ts_result = compute_timestamp_integrity_diff_s(rec.output_dir)
                else:
                    ts_result = None
                if ts_result is not None:
                    diff_s = ts_result
                    ts_ok = diff_s <= TIMESTAMP_INTEGRITY_THRESHOLD_S
                    ts_summary = (
                        "Timestamp integrity: "
                        f"drift = {diff_s:.6f} s "
                        f"(threshold = {TIMESTAMP_INTEGRITY_THRESHOLD_S:.3f} s)"
                    )
                    rec.timestamp_integrity_ok = bool(ts_ok)
                    rec.timestamp_integrity_diff_s = float(diff_s)
                    rec.timestamp_integrity_summary = ts_summary
                    if not ts_ok:
                        rec.output.append(ts_summary)
                    (logger.info if ts_ok else logger.error)(ts_summary)
            except (OSError, ValueError, RuntimeError) as e:
                rec.output.append(f"Timestamp integrity check error: {e}")
            self._emit_final_size_warnings(rec)
            rec.status = "completed"
            rec.processing_started_at = None
        except RuntimeError as e:
            rec.status = "error"
            rec.output.append(f"Error during recording: {e}")
        finally:
            # Detach the temporary log handler
            try:
                if self._log_handler is not None:
                    logging.getLogger().removeHandler(self._log_handler)
            except Exception:  # pylint: disable=broad-except
                pass
            self._log_handler = None

    def get_recording_status(self, recording_id: str) -> dict | None:
        """Return current status, elapsed time, and incremental output since last call."""
        rec = self.active_recordings.get(recording_id)
        if not rec:
            return None
        elapsed = int(time.time() - rec.start_time)
        # If processing but the worker thread ended already, flip to completed immediately
        if rec.status == "processing" and rec.process and not rec.process.is_alive():
            rec.status = "completed"
            rec.processing_started_at = None
        # incremental output
        key = f"{recording_id}_idx"
        last = getattr(self, key, 0)
        new_out = rec.output[last:]
        setattr(self, key, len(rec.output))
        return {
            "status": rec.status,
            "elapsed": elapsed,
            "output": new_out,
            "errors": list(rec.errors),
            "output_dir": str(rec.output_dir) if rec.output_dir is not None else None,
            "error": rec.output[-1] if rec.status == "error" and rec.output else None,
            "integrity_ok": rec.integrity_ok,
            "integrity_summary": rec.integrity_summary,
            "timestamp_integrity_ok": rec.timestamp_integrity_ok,
            "timestamp_integrity_diff_s": rec.timestamp_integrity_diff_s,
            "timestamp_integrity_summary": rec.timestamp_integrity_summary,
        }

    def stop_recording(self, recording_id: str):
        """Cancel an ongoing recording, cleaning up partial data."""
        rec = self.active_recordings.get(recording_id)
        if not rec:
            return False, "Recording not found"
        # Signal cancellation across pipeline and terminate child processes
        try:
            cancelled = cancel_running()
            if cancelled:
                # Mark as cancelling; final status will be set by
                # background thread when cleanup finishes
                rec.status = "cancelling"
                rec.output.append(
                    "Cancelling recording... cleaning up processes and partial data"
                )
                return True, "Cancelling"
            return False, "No active recording to cancel"
        except RuntimeError as e:
            rec.output.append(f"Error cancelling recording: {e}")
            rec.status = "error"
            return False, f"Failed to cancel recording: {e}"

    def finish_recording(self, recording_id: str):
        """Signal the recording to finish early, preserving partial data."""
        rec = self.active_recordings.get(recording_id)
        if not rec:
            return False, "Recording not found"
        # Signal finish and preserve partial data
        try:
            finished = finish_running()
            if finished:
                rec.status = "processing"
                rec.processing_started_at = time.time()
                rec.output.append("Recording finished early by user; preserving data")
                return True, "Recording finishing"
            return False, "No active recording to finish"
        except RuntimeError as e:
            rec.output.append(f"Error finishing recording: {e}")
            rec.status = "error"
            return False, f"Failed to finish recording: {e}"
