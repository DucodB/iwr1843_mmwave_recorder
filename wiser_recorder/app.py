"""Flask app that serves the WISE Dataset Recorder UI and recording APIs."""

# pylint: disable=no-member, import-error
import concurrent.futures
import csv
import json
import logging
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request as urllib_request
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError

import cv2
from flask import Flask, Response, jsonify, request
from flask_cors import CORS

from phasespace import stream_manager
from phasespace.context import Context
from phasespace.data_types import Type as OWLType
from phasespace.get_profiles import get_profiles as ps_get_profiles
from phasespace.scan import Scan
from planrec.config import (
    MOCAP_PHASESPACE,
    MOCAP_VICON,
    SiteConfig,
    load_active_site_config,
)

from .basler_routes import _BASLER_AVAILABLE, basler_manager
from .basler_routes import bp as basler_bp
from .recording_service import RecordingService
from .settings import get as get_setting


# --- Shared viewer state (single OWL connection for all SSE clients) ---
_viewer_lock = threading.Lock()
_viewer_clients: int = 0
_viewer_thread: threading.Thread | None = None
_viewer_frame_cond = threading.Condition()
_viewer_frame_count: int = 0
_viewer_latest_frame: dict | None = None
_viewer_device: str = ""


def _viewer_worker(device: str) -> None:
    """Background thread: maintains one OWL connection and publishes marker frames.

    Stops the keep-alive stream before connecting to avoid simultaneous initialize()
    conflicts on the PhaseSpace server, then restarts it when the viewer closes.
    """
    global _viewer_frame_count, _viewer_latest_frame, _viewer_thread

    TARGET_FPS = 30
    FRAME_INTERVAL = 1.0 / TARGET_FPS

    # Stop keep-alive so the server only handles one initialize() at a time
    was_streaming = stream_manager.is_streaming()
    if was_streaming:
        stream_manager.stop_stream()
        time.sleep(1.5)  # let the subprocess fully disconnect before we connect

    owl = None
    try:
        owl = Context()
        owl.open(device, "timeout=5000000")
        owl.initialize("timeout=5000000 event.markers=1 event.rigids=0")
        owl.option("system.LEDPower", 1.0)
        owl.streaming(1)

        last_yield = 0.0
        last_ts = time.monotonic()

        while True:
            with _viewer_lock:
                if _viewer_clients <= 0:
                    break
            evt = owl.next_event(100_000)
            if evt and evt.type_id == OWLType.FRAME and "markers" in evt:
                now = time.monotonic()
                if now - last_yield < FRAME_INTERVAL:
                    continue
                dt = now - last_ts
                fps = round(1.0 / dt if dt > 0 else 0.0, 0)
                last_ts = now
                last_yield = now
                markers = [
                    {
                        "id": int(m.id),
                        "x": round(float(m.x), 1),
                        "y": round(float(m.y), 1),
                        "z": round(float(m.z), 1),
                        "cond": round(float(m.cond), 1),
                    }
                    for m in evt.markers
                ]
                with _viewer_frame_cond:
                    _viewer_latest_frame = {"markers": markers, "fps": int(fps)}
                    _viewer_frame_count += 1
                    _viewer_frame_cond.notify_all()
    except Exception:
        pass
    finally:
        if owl is not None:
            try:
                owl.done()
            except Exception:
                pass
            try:
                owl.close()
            except Exception:
                pass
        # Restart keep-alive if it was running before the viewer opened
        if was_streaming:
            try:
                stream_manager.start_stream(device=device)
            except Exception:
                pass
        with _viewer_lock:
            _viewer_thread = None
        # Wake all waiting SSE generators so they can detect the thread died
        with _viewer_frame_cond:
            _viewer_frame_cond.notify_all()


def _get_site_config() -> SiteConfig:
    """Active recorder site config, or the built-in (TU Delft) defaults.

    Loaded once per call so a copied-in settings/recorder_config.yaml is
    picked up without restarting the server.
    """
    _, cfg = load_active_site_config()
    return cfg if cfg is not None else SiteConfig()


def _receiver_ips() -> dict[str, str]:
    """Receiver short name → IP from the active site config."""
    return {rcv.short_name: str(rcv.addr) for rcv in _get_site_config().receivers}


@dataclass
class RecorderConfig:
    """Configuration for the recorder app."""

    server_ip: str = "192.168.10.230"
    record_phasespace: bool = False
    record_csi: bool = False
    record_webcam: bool = False
    record_phone: bool = False
    record_basler: bool = False
    record_mmwave: bool = False
    enable_led: bool = True

    start_delay: int = 1
    duration: int = 20
    phasespace_profile: str = ""


_SETTINGS_DIR = Path.cwd() / "settings"
_ACTIVITIES_PATH = _SETTINGS_DIR / "recording_activities.csv"
_PERSON_LABELS_PATH = _SETTINGS_DIR / "person_name_labels.json"


def _discover_person_csv_names() -> list[str]:
    """Return sorted list of names from recording_activities_<name>.csv files."""
    names = []
    for path in _SETTINGS_DIR.glob("recording_activities_*.csv"):
        m = re.match(r"recording_activities_(.+)\.csv$", path.name)
        if m:
            names.append(m.group(1))
    return sorted(names)


def _get_person_labels() -> dict[str, int]:
    """Return stable name→label mapping, assigning new labels for newly discovered names."""
    existing: dict[str, int] = {}
    if _PERSON_LABELS_PATH.exists():
        try:
            existing = json.loads(_PERSON_LABELS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = {}

    discovered = _discover_person_csv_names()
    changed = False
    used_labels: set[int] = set(existing.values())
    next_label = 0
    for name in discovered:
        if name not in existing:
            while next_label in used_labels:
                next_label += 1
            existing[name] = next_label
            used_labels.add(next_label)
            changed = True

    if changed:
        try:
            _PERSON_LABELS_PATH.write_text(
                json.dumps(existing, indent=2, sort_keys=True), encoding="utf-8"
            )
        except OSError:
            pass

    return existing


def _get_activities_path_for_name(name: str | None) -> Path:
    """Return the activities CSV path for a given person name, or default if None/unknown."""
    if name:
        candidate = _SETTINGS_DIR / f"recording_activities_{name.lower()}.csv"
        if candidate.exists():
            return candidate
    return _ACTIVITIES_PATH


def _load_activities_from_csv(
    path: Path | None = None,
) -> tuple[list[dict], float | None]:
    """Load activities from CSV and return (rows, mtime)."""
    target = path or _ACTIVITIES_PATH
    if not target.exists():
        return [], None
    try:
        mtime = target.stat().st_mtime
        rows: list[dict] = []
        with target.open("r", encoding="utf-8") as f:
            rdr = csv.DictReader(f)
            for row in rdr:
                try:
                    rows.append(
                        {
                            "recording_id": int(row.get("recording_id", 0)),
                            "segment_index": int(row.get("segment_index", 0)),
                            "duration_seconds": int(row.get("duration_seconds", 0)),
                            "activity_id": int(row.get("activity_id", 0)),
                            "activity_name": str(row.get("activity_name", "")).strip(),
                        }
                    )
                except (TypeError, ValueError):
                    continue
        return rows, mtime
    except OSError:
        return [], None


def _predict_next_session_dir(activities_recording_id: str | None = None) -> Path:
    """Return the Path that create_record_dir would create, without creating it."""
    base_dir = Path.cwd() / "data"
    if activities_recording_id is not None:
        try:
            idx = int(activities_recording_id)
        except (ValueError, TypeError):
            idx = None
    else:
        idx = None

    if idx is None:
        max_idx = -1
        for d in base_dir.glob("session_*"):
            if not d.is_dir():
                continue
            try:
                n = int(str(d.name).split("_")[-1])
                if n > max_idx:
                    max_idx = n
            except ValueError:
                continue
        idx = max_idx + 1

    return base_dir / f"session_{idx:02d}"


def create_app() -> Flask:
    """Create and configure the Flask app instance."""
    app = Flask(__name__)
    CORS(app)

    # Reduce logs spat out by the flask app.
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    # Avoid duplicate log lines (Flask app logger + root logger)
    app.logger.propagate = False

    # Configure colored console logging (keep UI log handler plain)
    try:

        class _ColoredFormatter(logging.Formatter):
            COLORS = {
                "DEBUG": "\033[36m",  # cyan
                "INFO": "\033[32m",  # green
                "WARNING": "\033[33m",  # yellow
                "ERROR": "\033[31m",  # red
                "CRITICAL": "\033[1;31m",  # bold red
            }
            RESET = "\033[0m"

            def format(self, record: logging.LogRecord) -> str:  # noqa: D401
                level = record.levelname
                color = self.COLORS.get(level, "")
                reset = self.RESET if color else ""
                # Colorize levelname only; leave message clean for file/UI handlers
                original_levelname = record.levelname
                try:
                    record.levelname = f"{color}{original_levelname}{reset}"
                    return super().format(record)
                finally:
                    record.levelname = original_levelname

        def _setup_colored_console(target_logger: logging.Logger) -> None:
            # Only attach once
            for h in target_logger.handlers:
                if getattr(h, "_wise_colored", False):
                    return
            # Only enable in TTY
            if hasattr(sys.stderr, "isatty") and not sys.stderr.isatty():
                return
            sh = logging.StreamHandler(stream=sys.stderr)
            sh.setLevel(logging.INFO)
            # Only time (HH:MM:SS), no date, no module name, no milliseconds
            fmt = _ColoredFormatter(
                "%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
            )
            sh.setFormatter(fmt)
            setattr(sh, "_wise_colored", True)
            target_logger.addHandler(sh)

        # Configure root logger (for library logs and our modules)
        _setup_colored_console(logging.getLogger())
        # Replace Flask app logger handlers with a colored console handler to ensure color
        for h in list(app.logger.handlers):
            try:
                app.logger.removeHandler(h)
            except (ValueError, RuntimeError):
                # Ignore rare issues when removing handlers
                continue
        _setup_colored_console(app.logger)
    except Exception:  # pylint: disable=broad-except
        # Coloring is best-effort; ignore failures
        pass

    # Create recording manager for all endpoints
    recording_manager = RecordingService()

    # Cache for activities CSV with modification time tracking
    _activities_cache: dict = {"mtime": None, "data": None}

    # Register blueprints
    app.register_blueprint(basler_bp)

    @app.route("/api/person-names")
    def get_person_names() -> Response:
        """Return stable name→label mapping for persons with named activity CSVs."""
        labels = _get_person_labels()
        persons = [
            {"name": name, "label": label, "display_name": name.capitalize()}
            for name, label in sorted(labels.items(), key=lambda x: x[1])
        ]
        return jsonify({"ok": True, "persons": persons})

    @app.route("/api/activities/timestamp")
    def get_activities_timestamp() -> Response:
        """Return modification timestamp of the activities CSV (optionally person-specific)."""
        name = request.args.get("name", "").strip().lower() or None
        path = _get_activities_path_for_name(name)
        if not path.exists():
            return jsonify({"ok": False, "error": "File not found"})
        try:
            mtime = path.stat().st_mtime
            return jsonify({"ok": True, "mtime": mtime})
        except OSError as e:
            return jsonify({"ok": False, "error": str(e)})

    @app.route("/api/activities")
    def get_activities() -> tuple[Response, int] | Response:
        """Return activities schedule from CSV (default or person-specific via ?name=)."""
        name = request.args.get("name", "").strip().lower() or None
        path = _get_activities_path_for_name(name)
        source_label = f"settings/{path.name}"

        if not path.exists():
            return (
                jsonify({"ok": False, "error": f"{source_label} not found"}),
                404,
            )
        try:
            current_mtime = path.stat().st_mtime
            # Use in-memory cache only for the default activities file
            if path == _ACTIVITIES_PATH:
                if (
                    _activities_cache["mtime"] is not None
                    and _activities_cache["mtime"] == current_mtime
                    and _activities_cache["data"] is not None
                ):
                    return jsonify(_activities_cache["data"])
            rows, mtime = _load_activities_from_csv(path)
            if mtime is None:
                return jsonify({"ok": False, "error": "Failed to read activities"}), 500
            response_data = {
                "ok": True,
                "source": source_label,
                "rows": rows,
                "mtime": mtime,
            }
            if path == _ACTIVITIES_PATH:
                _activities_cache["mtime"] = mtime
                _activities_cache["data"] = response_data
            return jsonify(response_data)
        except OSError as e:
            return (
                jsonify({"ok": False, "error": f"Failed to read activities: {e}"}),
                500,
            )

    @app.route("/api/activities/save", methods=["POST"])
    def save_activities() -> tuple[Response, int] | Response:
        """Overwrite settings/recording_activities.csv with submitted rows."""
        data = request.get_json(force=True) or {}
        rows = data.get("rows", [])
        try:
            with _ACTIVITIES_PATH.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "recording_id",
                        "segment_index",
                        "duration_seconds",
                        "activity_id",
                        "activity_name",
                    ],
                )
                writer.writeheader()
                for row in rows:
                    writer.writerow(
                        {
                            "recording_id": int(row["recording_id"]),
                            "segment_index": int(row["segment_index"]),
                            "duration_seconds": int(row["duration_seconds"]),
                            "activity_id": int(row["activity_id"]),
                            "activity_name": str(row["activity_name"]).strip(),
                        }
                    )
            _activities_cache["mtime"] = None
            _activities_cache["data"] = None
            return jsonify({"ok": True})
        except (KeyError, TypeError, ValueError) as e:
            return jsonify({"ok": False, "error": f"Invalid row data: {e}"}), 400
        except OSError as e:
            return (
                jsonify({"ok": False, "error": f"Failed to write activities: {e}"}),
                500,
            )

    @app.route("/")
    def index():
        return (Path(__file__).resolve().parents[1] / "recorder.html").read_text(
            encoding="utf-8"
        )

    # Recorder-only API
    @app.route("/api/preflight", methods=["POST"])
    def preflight():
        data = request.get_json(force=True) or {}

        config = RecorderConfig(
            server_ip=data.get("server_ip", "192.168.10.230"),
            record_phasespace=bool(data.get("record_phasespace", False)),
            record_csi=bool(data.get("record_csi", False)),
            record_webcam=bool(data.get("record_webcam", False)),
            record_phone=bool(data.get("record_phone", False)),
            record_basler=bool(data.get("record_basler", False)),
            record_mmwave=bool(data.get("record_mmwave", False)),
            enable_led=bool(data.get("enable_led", True)),
            start_delay=data.get("start_delay", 1),
            duration=data.get("duration", 20),
            phasespace_profile=data.get("profile", ""),
        )

        # Validate configuration
        errors = validate_config(config)

        # Check mocap connectivity per the site's backend
        if config.record_phasespace and not errors:
            _backend = _get_site_config().mocap.backend
            if _backend == MOCAP_PHASESPACE:
                check_phasespace_connectivity(config.server_ip, errors)
            elif _backend == MOCAP_VICON:
                check_viconic_connectivity(errors)

        # Create data directory if not exists
        data_dir = Path.cwd() / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        # Webcam availability
        if config.record_webcam:
            check_webcam_availability(errors)

        # Phone camera prerequisites (best-effort): adb must exist
        if config.record_phone:
            if shutil.which("adb") is None:
                errors.append("adb not found in PATH; required for phone camera")

        # CSI prerequisites (best-effort): ssh must exist and remote host reachable
        if config.record_csi:
            check_csi_host_availability(errors)
            csi_receivers = data.get("csi_receivers") or None
            if isinstance(csi_receivers, list):
                csi_receivers = [str(r) for r in csi_receivers if r] or None
            check_asus_receivers(errors, csi_receivers)

        return jsonify(
            {
                "ok": len(errors) == 0,
                "errors": errors,
                "server_now": int(time.time()),
                "server_now_us": int(time.time() * 1_000_000),
            }
        )

    @app.route("/api/recorder-state")
    def recorder_state():
        blocking_id = recording_manager.has_blocking_activity()
        if blocking_id:
            status = recording_manager.get_recording_status(blocking_id) or {}
            return jsonify(
                {
                    "busy": True,
                    "blocking_id": blocking_id,
                    "status": status.get("status", "unknown"),
                }
            )
        return jsonify({"busy": False})

    @app.route("/api/profiles")
    def get_profiles():
        device_ip = request.args.get("device", "192.168.10.230")
        result = ps_get_profiles(device_ip)
        return jsonify(result)

    @app.route("/api/phasespace/scan")
    def phasespace_scan():
        """Scan the local network for PhaseSpace servers.

        Strategy:
        1) Prefer ARP table lookup to find the known PhaseSpace MAC and return its IP immediately.
        2) Fallback to UDP broadcast scan if ARP doesn't yield the target.
        """
        target_mac = (get_setting("phasespace_mac") or "9c:6b:00:8a:3a:55").lower()

        # 1) Try ARP table first (Linux)
        try:
            try:
                proc = subprocess.run(
                    ["arp", "-n"],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                arp_out = proc.stdout or ""
                if not arp_out.strip():
                    # Some systems map `arp` without -n; try without flags
                    proc = subprocess.run(
                        ["arp"], check=False, capture_output=True, text=True, timeout=2
                    )
                    arp_out = proc.stdout or ""
            except (OSError, subprocess.TimeoutExpired):
                arp_out = ""

            if arp_out:
                # Parse lines like:
                # 192.168.10.230           ether   9c:6b:00:8a:3a:55   C                   enp100s0
                pat = re.compile(
                    r"^(?P<ip>(?:\d{1,3}\.){3}\d{1,3})\s+\S+\s+(?P<mac>[0-9a-f:]{17})\b",
                    re.IGNORECASE,
                )
                for line in arp_out.splitlines():
                    m = pat.search(line.strip())
                    if not m:
                        continue
                    ip = m.group("ip").strip()
                    mac = m.group("mac").strip().lower()
                    if mac == target_mac.lower():
                        return jsonify(
                            {
                                "ok": True,
                                "servers": [{"ip": ip, "mac": mac, "source": "arp"}],
                            }
                        )
        except Exception:  # pylint: disable=broad-except
            # Ignore ARP parsing errors and fallback to UDP
            pass

        # 2) Fallback to UDP broadcast-based discovery
        try:
            sc = Scan()
            try:
                sc.send("wise-recorder")
            except Exception:  # pylint: disable=broad-except
                pass
            found = sc.listen(1_000_000)  # 1s
            out = []
            for s in found or []:
                try:
                    parts = s.split()
                    ip = None
                    for p in parts:
                        if p.startswith("ip="):
                            ip = p.split("=", 1)[1]
                            break
                    if ip:
                        out.append({"ip": ip, "raw": s, "source": "udp"})
                except Exception:  # pylint: disable=broad-except
                    continue
            return jsonify({"ok": True, "servers": out})
        except Exception as e:  # pylint: disable=broad-except
            return jsonify({"ok": False, "error": str(e)}), 500

    @app.route("/api/led/ports")
    def led_ports():
        """List candidate serial ports for ESP LED (no pyserial required)."""
        try:
            base = Path("/dev")
            patterns = ["ttyACM*", "ttyUSB*"]
            ports = []
            for pat in patterns:
                ports.extend([str(p) for p in base.glob(pat)])
            ports = sorted(ports)
            return jsonify({"ok": True, "ports": ports})
        except Exception as e:  # pylint: disable=broad-except
            return jsonify({"ok": False, "error": str(e), "ports": []}), 500

    @app.route("/api/site-config", methods=["GET"])
    def site_config():
        """Expose the active recorder site config to the web UI."""
        cfg = _get_site_config()
        is_5ghz = (cfg.channel.center_freq_hz or 0) > 4_000_000_000 or (
            cfg.channel.number > 14
        )
        return jsonify(
            {
                "site": cfg.site,
                "mocap_backend": cfg.mocap.backend,
                "receivers": [rcv.short_name for rcv in cfg.receivers],
                "phasespace_ip": cfg.mocap.phasespace.server_ip,
                "viconic": {
                    "addr": str(cfg.mocap.viconic.addr),
                    "port": int(cfg.mocap.viconic.port),
                },
                "band": "5ghz" if is_5ghz else "2.4ghz",
                "hardware": {
                    "basler": cfg.hardware.basler,
                    "webcam": cfg.hardware.webcam,
                    "phone": cfg.hardware.phone,
                    "esp_led": cfg.hardware.esp_led,
                    "band_toggle": cfg.hardware.band_toggle,
                },
            }
        )

    @app.route("/api/device-status", methods=["GET"])
    def device_status():
        """Probe all peripheral devices and return reachability booleans."""
        site_cfg = _get_site_config()
        ps_ip = request.args.get("ps_ip", site_cfg.mocap.phasespace.server_ip)
        _usrp_ip = str(site_cfg.transmitter.addr)
        _tcp_timeout = 0.5

        def _probe_tcp(ip: str, port: int) -> bool:
            try:
                with socket.create_connection((ip, port), timeout=_tcp_timeout):
                    return True
            except OSError:
                return False

        def _probe_ping(ip: str) -> bool:
            try:
                r = subprocess.run(
                    ["ping", "-c", "1", "-W", "1", ip], capture_output=True, timeout=1.5
                )
                return r.returncode == 0
            except Exception:
                return False

        # Mocap probe follows the site's backend: PhaseSpace HTTP interface,
        # or the viconic server on the Windows machine (vicon backend).
        if site_cfg.mocap.backend == MOCAP_PHASESPACE:
            mocap_check = (ps_ip, 80)
        else:
            mocap_check = (
                str(site_cfg.mocap.viconic.addr),
                int(site_cfg.mocap.viconic.port),
            )

        # TCP-probeable devices only (no ICMP ping to avoid blocking Flask)
        tcp_checks: dict[str, tuple[str, int]] = {
            "mocap": mocap_check,
            "usrp": (_usrp_ip, int(site_cfg.transmitter.port)),
            **{
                name: (ip, 22) for name, ip in _receiver_ips().items()
            },  # SSH always open
        }

        all_tasks: dict[str, tuple[str, int]] = {**tcp_checks}

        def _run(key: str, ip: str, port: int) -> tuple[str, bool]:
            return key, _probe_tcp(ip, port)

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(len(all_tasks), 1)
        ) as pool:
            futures_map = {
                pool.submit(_run, k, ip, port): k for k, (ip, port) in all_tasks.items()
            }
            result = {
                futures_map[f]: f.result()[1]
                for f in concurrent.futures.as_completed(futures_map)
            }

        # Basler cameras: use manager connection state (no network ping needed)
        if _BASLER_AVAILABLE and basler_manager is not None:
            try:
                bs = basler_manager.get_status()
                connected_indices = set(bs.get("connected_cam_indices", []))
                n_cams = len(bs["settings"].get("cameras", []))
                for i in range(n_cams):
                    result[f"cam{i}"] = i in connected_indices
                # Also expose the manager state so the UI can tell connecting vs disconnected
                result["basler_state"] = bs.get("state", "disconnected")
            except Exception:
                app.logger.warning(
                    "basler: device_status get_status() failed", exc_info=True
                )

        return jsonify(result)

    @app.route("/api/phasespace/stream/start", methods=["POST"])
    def start_phasespace_stream():
        data = request.get_json(force=True) or {}
        device = data.get("device", RecorderConfig.server_ip)
        profile = data.get("profile", "")
        source = data.get("source", "")
        # Optional directory to put stream outputs (temp by default)
        outdir = data.get("output_dir")
        # Determine which profile will be used: if not provided, fetch default
        used_profile = profile
        try:
            if not used_profile:
                prof_info = ps_get_profiles(device)
                if prof_info.get("status") == "success":
                    used_profile = prof_info.get("default_profile", "")
        except Exception:  # pylint: disable=broad-except
            pass
        ok = stream_manager.start_stream(device=device, profile=profile, out_dir=outdir)
        if ok:
            try:
                if source == "keepalive":
                    print(
                        f"[keep-alive] PhaseSpace stream pulsed on {device}"
                        f" with profile: {used_profile or '<default>'}",
                        flush=True,
                    )
                app.logger.info(
                    "PHASESPACE STREAM: starting on %s with profile: %s",
                    device,
                    used_profile or "<default>",
                )
            except Exception:  # pylint: disable=broad-except
                pass
            return jsonify(
                {"ok": True, "streaming": True, "used_profile": used_profile or None}
            )
        return jsonify({"ok": False, "error": "Failed to start PhaseSpace stream"}), 500

    @app.route("/api/phasespace/stream/stop", methods=["POST"])
    def stop_phasespace_stream():
        ok = stream_manager.stop_stream()
        if ok:
            return jsonify({"ok": True, "streaming": False})
        return jsonify({"ok": False, "error": "Failed to stop PhaseSpace stream"}), 500

    @app.route("/api/phasespace/stream/status")
    def phasespace_stream_status():
        return jsonify({"streaming": stream_manager.is_streaming()})

    @app.route("/api/phasespace/marker-health")
    def phasespace_marker_health():
        """Return how stale the active recording's PhaseSpace marker data is.

        The ps_heartbeat file in the session folder is updated once per second
        while frames are being received. If it goes stale the UI shows a warning.
        Returns: { ok, ready, age_s } where age_s is seconds since last frame
        (null if heartbeat file doesn't exist yet).
        """
        active_id = recording_manager.has_blocking_activity()
        if not active_id:
            return jsonify({"ok": False, "error": "no_recording"})
        rec = recording_manager.active_recordings.get(active_id)
        if not rec:
            return jsonify({"ok": False, "error": "not_found"})
        out_dir = rec.live_output_dir
        if out_dir is None:
            return jsonify({"ok": True, "ready": False, "age_s": None})
        heartbeat = Path(out_dir) / "ps_heartbeat"
        if not heartbeat.exists():
            return jsonify({"ok": True, "ready": True, "age_s": None})
        age = time.time() - heartbeat.stat().st_mtime
        return jsonify({"ok": True, "ready": True, "age_s": round(age, 1)})

    @app.route("/api/phasespace/led-power", methods=["POST"])
    def phasespace_led_power():
        """Set PhaseSpace marker LED brightness/power on the device.

        Body JSON:
          { device: string (IP or host), value: number }

        Notes:
        - Accepts value in [0,1] or [0,100]; if > 1, it's treated as percent/100.
        - Uses OWL option key 'system.LEDPower' (as used by PhaseSpace viewer).
        - Applies value immediately via a short-lived connection (no active stream required).
        """
        data = request.get_json(force=True) or {}
        device = data.get("device", RecorderConfig.server_ip)
        value_raw = data.get("value", 1)
        try:
            v = float(value_raw)
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "Invalid value"}), 400
        if v > 1.0:
            v = v / 100.0
        # clamp to [0,1]
        v = max(0.0, min(1.0, v))
        # Log request receipt for visibility even if device apply fails
        app.logger.info("PHASESPACE LED POWER: request device=%s value=%.3f", device, v)
        # Known working option key from the official viewer
        option_key = "system.LEDPower"
        owl = None
        try:
            owl = Context()
            owl.open(device, "timeout=5000000")
            # Initialize minimally; avoid enabling streaming
            owl.initialize("event.markers=0 event.rigids=0")
            # Apply directly via known key
            owl.option(option_key, v)
        except (RuntimeError, OSError, ValueError) as e:
            return jsonify({"ok": False, "error": f"Failed to set LED power: {e}"}), 500
        finally:
            if owl is not None:
                try:
                    owl.done()
                except (RuntimeError, OSError, AttributeError):
                    pass
                try:
                    owl.close()
                except (RuntimeError, OSError, AttributeError):
                    pass
        app.logger.info(
            "PHASESPACE LED POWER: applied value %.3f via key=%s (device=%s)",
            v,
            option_key,
            device,
        )
        return jsonify(
            {
                "ok": True,
                "device": device,
                "value": v,
                "applied_key": option_key,
            }
        )

    @app.route("/viewer")
    def viewer_page():
        return (Path(__file__).resolve().parents[1] / "viewer.html").read_text(
            encoding="utf-8"
        )

    @app.route("/api/phasespace/marker-names")
    def phasespace_marker_names():
        """Return marker ID→name mapping from settings/marker_names.csv as {id_str: name}."""
        path = Path(__file__).resolve().parents[2] / "settings" / "marker_names.csv"
        names: dict[str, str] = {}
        try:
            with path.open("r", encoding="utf-8") as f:
                for row in csv.reader(f):
                    if not row:
                        continue
                    try:
                        mid = int(row[0])
                        name = (row[1] if len(row) > 1 else f"LED_{mid}").strip()
                        if name and name != "-":
                            names[str(mid)] = name
                    except (ValueError, IndexError):
                        continue
        except OSError:
            pass
        return jsonify(names)

    @app.route("/api/phasespace/markers/stream")
    def phasespace_markers_stream():
        """SSE endpoint that streams live PhaseSpace marker positions.

        Uses a single shared OWL connection (background thread) for all clients.
        Query params:
          device  PhaseSpace server IP (default: 192.168.10.230)
        """
        from flask import stream_with_context

        global _viewer_clients, _viewer_thread, _viewer_device

        device = request.args.get("device", RecorderConfig.server_ip)

        # Register this client and ensure the background thread is running
        with _viewer_lock:
            _viewer_clients += 1
            if _viewer_thread is None or not _viewer_thread.is_alive():
                _viewer_device = device
                _viewer_thread = threading.Thread(
                    target=_viewer_worker, args=(device,), daemon=True
                )
                _viewer_thread.start()

        def generate():
            last_seen = 0
            try:
                while True:
                    with _viewer_frame_cond:
                        # Wait up to 2s for a new frame or thread death
                        _viewer_frame_cond.wait_for(
                            lambda: _viewer_frame_count > last_seen or _viewer_thread is None,
                            timeout=2.0,
                        )
                        if _viewer_frame_count > last_seen and _viewer_latest_frame is not None:
                            frame = _viewer_latest_frame
                            last_seen = _viewer_frame_count
                        elif _viewer_thread is None:
                            yield f"data: {json.dumps({'error': 'OWL connection lost'})}\n\n"
                            return
                        else:
                            yield ": keepalive\n\n"
                            continue
                    yield f"data: {json.dumps(frame)}\n\n"
            except (GeneratorExit, BrokenPipeError, OSError):
                pass
            finally:
                global _viewer_clients
                with _viewer_lock:
                    _viewer_clients = max(0, _viewer_clients - 1)

        return Response(
            stream_with_context(generate()),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.route("/api/usrp-sync", methods=["POST"])
    def usrp_sync():
        """Proxy a synchronization command to the USRP HTTP API.

        Posts to the active site's usrpulse transmitter (http://<addr>:<port>/sync)
        with JSON body {"sync_source":"local"}. Returns success JSON or an error message.
        """
        transmitter = _get_site_config().transmitter
        url = f"http://{transmitter.addr}:{transmitter.port}/sync"

        payload = {"sync_source": "local"}
        data = json.dumps(payload).encode("utf-8")
        req = urllib_request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib_request.urlopen(req, timeout=5) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                try:
                    j = json.loads(body)
                except Exception:  # pylint: disable=broad-except
                    j = {"message": body.strip()}
                status = (j.get("status") or "").lower()
                if status == "success":
                    return jsonify(
                        {
                            "status": "success",
                            "message": j.get("message", "USRP synchronized."),
                        }
                    )
                return (
                    jsonify(
                        {
                            "status": "error",
                            "error": j.get("error")
                            or j.get("message")
                            or "Unknown error",
                        }
                    ),
                    500,
                )
        except (HTTPError, URLError) as e:
            return (
                jsonify(
                    {
                        "status": "error",
                        "error": f"Failed to contact USRP sync endpoint: "
                        f"{getattr(e, 'reason', str(e))}",
                    }
                ),
                502,
            )

    @app.route("/api/start-recording", methods=["POST"])
    def start_recording():
        data = request.get_json()
        start_delay = data.get("start_delay", 1)
        duration = data.get("duration", 20)
        profile = data.get("profile", "")
        server_ip = data.get("server_ip", "192.168.10.230")
        led_port = data.get("led_port") or ""
        # Selection flags
        record_phasespace = bool(data.get("record_phasespace", False))
        record_csi = bool(data.get("record_csi", False))
        record_webcam = bool(data.get("record_webcam", False))
        record_phone = bool(data.get("record_phone", False))
        record_mmwave = bool(data.get("record_mmwave", False))
        enable_led = bool(data.get("enable_led", True))
        # File sink selections
        save_parquet = bool(data.get("save_parquet", True))
        save_c3d = bool(data.get("save_c3d", True))
        save_csv = bool(data.get("save_csv", False))
        # Person label for CSI data
        person_label = int(data.get("person_label", 0))
        # WiFi band selection ("2.4ghz" or "5ghz"); None = use settings
        wifi_band = data.get("wifi_band") or None
        # CSI receiver selection (list of names); None/empty = all
        csi_receivers = data.get("csi_receivers") or None
        if isinstance(csi_receivers, list):
            csi_receivers = [str(r) for r in csi_receivers if r] or None
        # Basler camera selection
        record_basler = bool(data.get("record_basler", False))
        basler_cameras = data.get("basler_cameras") or None
        if isinstance(basler_cameras, list):
            basler_cameras = [
                int(c) for c in basler_cameras if str(c).isdigit()
            ] or None
        # Activities recording ID (only set when UI has activities panel open)
        activities_recording_id = data.get("activities_recording_id") or None
        if activities_recording_id is not None:
            activities_recording_id = str(activities_recording_id)
        # Person name for activity CSV selection (e.g. "fabian" → recording_activities_fabian.csv)
        activities_person_name = data.get("activities_person_name") or None
        if activities_person_name is not None:
            activities_person_name = str(activities_person_name).strip().lower()
        # Client sends this after user confirmed overwriting an existing session folder
        confirm_overwrite = bool(data.get("confirm_overwrite", False))

        # Warn if the target session folder already exists (unless the user already confirmed)
        if not confirm_overwrite:
            predicted_dir = _predict_next_session_dir(activities_recording_id)
            if predicted_dir.exists() and any(predicted_dir.iterdir()):
                return (
                    jsonify(
                        {
                            "session_conflict": True,
                            "session_dir": predicted_dir.name,
                            "error": (
                                f"Session folder '{predicted_dir.name}' already exists "
                                "and is not empty. Overwrite?"
                            ),
                        }
                    ),
                    409,
                )

        # Disallow new starts while a blocking activity exists
        blocking_id = recording_manager.has_blocking_activity()
        if blocking_id:
            # surface the status of the blocking recording
            blocking_status = recording_manager.get_recording_status(blocking_id) or {}
            return (
                jsonify(
                    {
                        "error": "Recorder is busy",
                        "blocking_id": blocking_id,
                        "blocking_status": blocking_status.get("status", "unknown"),
                    }
                ),
                409,
            )
        min_start_delay = int(get_setting("min_start_delay_seconds", 5))
        if not isinstance(start_delay, int) or start_delay < min_start_delay:
            return (
                jsonify(
                    {
                        "error": f"Start delay must be {min_start_delay} seconds or larger"
                    }
                ),
                400,
            )
        if not isinstance(duration, int) or duration < 1:
            return jsonify({"error": "Duration must be at least 1 second"}), 400
        if not (
            record_phasespace
            or record_csi
            or record_webcam
            or record_phone
            or record_basler
            or record_mmwave
        ):
            return jsonify({"error": "Select at least one data type to record"}), 400
        _mocap_backend = _get_site_config().mocap.backend
        if record_phasespace and not profile and _mocap_backend == MOCAP_PHASESPACE:
            return (
                jsonify(
                    {"error": "Profile must be specified when recording Phasespace"}
                ),
                400,
            )
        ip_pattern = r"^(?:[0-9]{1,3}\.){3}[0-9]{1,3}$"
        if not re.match(ip_pattern, server_ip):
            return jsonify({"error": "Invalid IP address format"}), 400
        recording_id, effective_start_delay = recording_manager.start_recording(
            start_delay,
            duration,
            profile,
            server_ip,
            record_phasespace,
            record_csi,
            record_webcam,
            record_phone,
            enable_led,
            # Do not propagate led_strength into pipeline; only led_port matters for ESP scheduling.
            extra={
                "led_port": led_port,
                "save_parquet": save_parquet,
                "save_c3d": save_c3d,
                "save_csv": save_csv,
                "person_label": person_label,
                "wifi_band": wifi_band,
                "csi_receivers": csi_receivers,
                "record_basler": record_basler,
                "record_mmwave": record_mmwave,
                "basler_cameras": basler_cameras,
                "activities_recording_id": activities_recording_id,
                "activities_person_name": activities_person_name,
                "overwrite_session": confirm_overwrite,
            },
        )
        # Capture server_now AFTER start_recording() so any blocking setup
        # (e.g. Basler camera probe) is already done and the countdown is correct.
        server_now = int(time.time())
        # Use effective_start_delay for timing calculations
        start_time = server_now + int(effective_start_delay)
        # Schedule optional PhaseSpace stream stop if requested and currently streaming
        try:
            if record_phasespace and stream_manager.is_streaming():
                # Stop stream X seconds after recording end (from settings)
                # Use effective_start_delay which includes stream initialization time
                auto_stop_after = int(
                    get_setting("marker_led_auto_stop_delay_seconds", 5)
                )
                stop_delay = (
                    int(effective_start_delay) + int(duration) + auto_stop_after
                )

                def _delayed_stop():
                    try:
                        stream_manager.stop_stream()
                    except Exception:  # pylint: disable=broad-except
                        pass

                t = threading.Timer(stop_delay, _delayed_stop)
                t.daemon = True
                t.start()
        except Exception:  # pylint: disable=broad-except
            pass

        # Build message with stream auto-start info if applicable
        message = f'Recording started with {effective_start_delay}s delay for {duration}s using profile "{profile}" and server IP {server_ip}'
        stream_auto_started = effective_start_delay > start_delay
        if stream_auto_started:
            message += f" (PhaseSpace stream auto-started, +{effective_start_delay - start_delay}s added for initialization)"

        return jsonify(
            {
                "success": True,
                "recording_id": recording_id,
                "start_delay": effective_start_delay,
                "start_time": start_time,
                "start_time_us": int(start_time) * 1_000_000,
                "server_now": server_now,
                "server_now_us": int(time.time() * 1_000_000),
                "timer_ui_offset_s": float(get_setting("ui_timer_offset_seconds", 0.0)),
                "message": message,
                "stream_auto_started": stream_auto_started,
                "will_auto_stop_ps_stream": record_phasespace,
            }
        )

    @app.route("/api/recording-status/<recording_id>")
    def get_recording_status(recording_id) -> tuple[Response, int] | Response:
        status = recording_manager.get_recording_status(recording_id)
        if status is None:
            return jsonify({"error": "Recording not found"}), 404
        return jsonify(status)

    @app.route("/api/activity-status")
    def activity_status() -> tuple[Response, int] | Response:
        """Return current and next activity for an ongoing recording
        based on settings/recording_activities.csv.

        Query params:
          recording_id (optional) - if provided, filter schedule to that recording only.

        If no active recording or file missing: appropriate error.
        """
        path = Path.cwd() / "settings" / "recording_activities.csv"
        if not path.exists():
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "settings/recording_activities.csv not found",
                    }
                ),
                404,
            )
        # Determine active recording (only one blocking at a time)
        active_id = recording_manager.has_blocking_activity()
        if not active_id:
            return jsonify({"ok": False, "error": "No active recording"}), 400
        rec_status = recording_manager.get_recording_status(active_id) or {}
        # Establish start epoch and duration
        start_epoch = int(rec_status.get("start_time", 0)) if rec_status else 0
        # Fallback: use internal start_time field if available
        rec_obj = recording_manager.active_recordings.get(active_id)
        if start_epoch == 0 and rec_obj:
            # start_time is wall time (float seconds since epoch) captured at creation
            start_epoch = int(rec_obj.start_time) + rec_obj.start_delay
        now_epoch = int(time.time())
        elapsed = max(0, now_epoch - start_epoch)
        # Load schedule
        rec_filter = request.args.get("recording_id")
        schedule: list[dict] = []
        try:
            with path.open("r", encoding="utf-8") as f:
                rdr = csv.DictReader(f)
                for row in rdr:
                    try:
                        rid = int(row.get("recording_id", 0))
                        if rec_filter is not None and str(rid) != rec_filter:
                            continue
                        schedule.append(
                            {
                                "recording_id": rid,
                                "segment_index": int(row.get("segment_index", 0)),
                                "duration_seconds": int(row.get("duration_seconds", 0)),
                                "activity_id": int(row.get("activity_id", 0)),
                                "activity_name": str(
                                    row.get("activity_name", "")
                                ).strip(),
                            }
                        )
                    except (TypeError, ValueError):
                        continue
        except OSError as e:
            return jsonify({"ok": False, "error": f"Failed to read schedule: {e}"}), 500
        if not schedule:
            return jsonify({"ok": False, "error": "No schedule entries"}), 400
        # Assume all segments belong to a single logical timeline if recording_id filter omitted
        # Build cumulative boundaries
        cumulative = []  # list of (start_s, end_s, entry)
        t_cursor = 0
        for seg in schedule:
            dur = seg["duration_seconds"]
            start_s = t_cursor
            end_s = t_cursor + dur
            cumulative.append((start_s, end_s, seg))
            t_cursor = end_s
        # Find current segment
        current = None
        next_seg = None
        for i, (s0, s1, entry) in enumerate(cumulative):
            if s0 <= elapsed < s1:
                current = {
                    "activity_name": entry["activity_name"],
                    "activity_id": entry["activity_id"],
                    "segment_index": entry["segment_index"],
                    "time_left": int(s1 - elapsed),
                    "segment_duration": entry["duration_seconds"],
                }
                if i + 1 < len(cumulative):
                    n_entry = cumulative[i + 1][2]
                    next_seg = {
                        "activity_name": n_entry["activity_name"],
                        "activity_id": n_entry["activity_id"],
                        "segment_index": n_entry["segment_index"],
                        "segment_duration": n_entry["duration_seconds"],
                    }
                break
        if current is None and elapsed >= t_cursor:
            # Past end
            return jsonify({"ok": True, "finished": True, "total_duration": t_cursor})
        return jsonify(
            {
                "ok": True,
                "recording_id": active_id,
                "elapsed": elapsed,
                "current": current,
                "next": next_seg,
                "schedule_total_duration": t_cursor,
            }
        )

    @app.route("/api/finish-recording/<recording_id>", methods=["POST"])
    def finish_recording(recording_id):
        success, message = recording_manager.finish_recording(recording_id)
        if success:
            return jsonify({"success": True, "message": message})
        return jsonify({"error": message}), 400

    return app


def validate_config(config: RecorderConfig) -> list[str]:
    """Validate the recorder configuration and return a list of error messages."""
    errors = []

    if not isinstance(config.start_delay, int) or config.start_delay < 5:
        errors.append("Start delay must be 5 seconds or larger")
    if not isinstance(config.duration, int) or config.duration < 1:
        errors.append("Duration must be at least 1 second")
    if not (
        config.record_phasespace
        or config.record_csi
        or config.record_webcam
        or config.record_phone
        or config.record_basler
        or config.record_mmwave
    ):
        errors.append("Select at least one data type to record")
    if (
        config.record_phasespace
        and _get_site_config().mocap.backend == MOCAP_PHASESPACE
        and not config.phasespace_profile
    ):
        errors.append("Profile must be specified when recording Phasespace")

    return errors


def check_phasespace_connectivity(server_ip: str, errors: list[str]) -> None:
    """Check connectivity to the PhaseSpace server and append errors if any."""
    try:
        result = ps_get_profiles(server_ip, timeout=5000000)
        if result.get("status") != "success":
            err = result.get("error")
            errors.append(f"Failed to reach PhaseSpace server at {server_ip}: {err}")
        elif not result.get("profiles"):
            errors.append("PhaseSpace reachable, but no profiles available")
    except ConnectionError as e:
        errors.append(f"Error contacting PhaseSpace server: {e}")


def check_viconic_connectivity(errors: list[str]) -> None:
    """Check that the viconic server (Vicon remote trigger) is reachable."""
    viconic = _get_site_config().mocap.viconic
    try:
        with socket.create_connection(
            (str(viconic.addr), int(viconic.port)), timeout=2.0
        ):
            pass
    except OSError as e:
        errors.append(
            f"viconic server not reachable at {viconic.addr}:{viconic.port} "
            f"(Vicon remote trigger): {e}"
        )


def check_webcam_availability(errors: list[str]) -> cv2.VideoCapture | None:
    """Check if a webcam is available and return the VideoCapture object or None."""
    try:
        # Try V4L2 backend first
        cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        ok = cap.isOpened()
        if ok:
            # Try to grab a single frame to ensure reads work
            ret, _ = cap.read()
            ok = ok and ret
        if not ok:
            errors.append("Webcam not detected or cannot read a frame from device 0")
            cap.release()
            return None
        return cap
    except (OSError, RuntimeError) as e:
        errors.append(f"Webcam check failed: {e}")
        return None


_ASUS_NEXMON_PORT = 5501
_ASUS_CHECK_TIMEOUT_S = 0.3  # 300 ms per receiver, all checked in parallel


def check_asus_receivers(errors: list[str], receivers: list[str] | None = None) -> None:
    """TCP-connect to nexmon port 5501 on each selected ASUS receiver in parallel.

    All connections are attempted concurrently so total wall time is at most
    _ASUS_CHECK_TIMEOUT_S regardless of how many receivers are checked.
    """
    receiver_ips = _receiver_ips()
    targets = receivers if receivers else list(receiver_ips.keys())
    to_check = [(name, receiver_ips[name]) for name in targets if name in receiver_ips]
    if not to_check:
        return

    def _probe(name: str, ip: str) -> str | None:
        try:
            with socket.create_connection(
                (ip, _ASUS_NEXMON_PORT), timeout=_ASUS_CHECK_TIMEOUT_S
            ):
                return None  # reachable
        except OSError:
            return name

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(to_check)) as pool:
        futures = {pool.submit(_probe, name, ip): name for name, ip in to_check}
        unreachable = [
            fut.result()
            for fut in concurrent.futures.as_completed(futures)
            if fut.result() is not None
        ]

    if unreachable:
        errors.append(
            f"ASUS receiver(s) not reachable (nexmon port {_ASUS_NEXMON_PORT}): "
            + ", ".join(sorted(unreachable))
            + " — is sensei running?"
        )


def check_csi_host_availability(errors: list[str]) -> None:
    """Check if the CSI host is reachable via SSH and append errors if any."""
    try:
        if shutil.which("ssh") is None:
            errors.append("ssh not found in PATH; required for CSI host checks")
        else:
            # Try a fast, non-interactive SSH to the configured alias 'sdr'
            cmd = [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=2",
                "sdr",
                "echo",
                "ok",
            ]
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError:
                errors.append(
                    "CSI host 'sdr' not reachable via SSH "
                    "(configure SSH or connect network)"
                )
    except (OSError, RuntimeError):
        # Do not block on unexpected env errors; surface a generic hint
        errors.append("Failed to verify CSI host availability")
