"""TI IWR1843BOOST 4D point cloud recorder library (x, y, z, doppler).

Provides dataclass-based configuration (`RadarProfile`, `RadarConfig`,
`RecordingResult`, `RecordingMetadata`), error type (`RadarError`), and
functions (`load_radar_profile`, `create_radar_config`,
`load_radar_config_from_toml`, `record`, `load_recording_npz`,
`load_metadata_json`, `now_us`, `datetime_to_us`) for orchestrating synchronized
mmWave radar recordings from an external application or GUI.

Timestamps are aligned to the system Unix epoch clock (e.g., PTP-disciplined)
using UART round-trip calibration, firmware ``SYNC_START_CYCLES`` (200 MHz MSS
counter), and the 600 MHz DSP frame-start cycle counter. Recordings are stored
as ``.npz`` arrays alongside a separate ``.json`` metadata file.

Can also be executed directly from the command line.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import struct
import threading
import time
import tomllib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import serial

logger = logging.getLogger(__name__)

_MAGIC_WORD: bytes = b"\x02\x01\x04\x03\x06\x05\x08\x07"
_HEADER_FMT: str = "<Q8I"
_HEADER_SIZE: int = struct.calcsize(_HEADER_FMT)  # 40 bytes
_TLV_HEADER_FMT: str = "<2I"
_TLV_HEADER_SIZE: int = struct.calcsize(_TLV_HEADER_FMT)  # 8 bytes
_TLV_DETECTED_POINTS: int = 1

_MSS_CLOCK_HZ: float = 200_000_000.0  # 200 MHz ARM Cortex-R4F PMU counter
_DSS_CLOCK_HZ: float = 600_000_000.0  # 600 MHz C674x DSP TSCL counter
_DEFAULT_CLI_PROMPT: bytes = b"mmwDemo:/>"

_STOP_SETTLE_S: float = 0.1
_READER_JOIN_TIMEOUT_S: float = 1.0
_SPIN_WAIT_MARGIN_US: int = 1_000
_POLL_INTERVAL_S: float = 0.001
_SYNC_END_GUARD_US: int = 50_000
_SYNC_DRIFT_TOLERANCE: float = 0.005

__all__ = [
    "RadarConfig",
    "RadarError",
    "RadarProfile",
    "RecordingMetadata",
    "RecordingResult",
    "create_radar_config",
    "datetime_to_us",
    "load_metadata_json",
    "load_radar_config_from_toml",
    "load_radar_profile",
    "load_recording_npz",
    "now_us",
    "record",
]


class RadarError(RuntimeError):
    """Base exception for radar configuration, communication, and recording errors."""


@dataclass
class RadarProfile:
    """Parsed TI IWR1843 ``.cfg`` profile commands and chirp/frame metadata.

    Attributes:
        commands: Cleaned CLI command lines excluding blank lines, ``%``
            comments, ``sensorStop``, and ``sensorStart``.
        raw_text: Unmodified text content of the ``.cfg`` profile.
        num_rx: Number of enabled receiver antennas (from ``channelCfg``).
        num_tx: Number of enabled transmitter antennas (from ``channelCfg``).
        idle_time_us: Chirp idle time in microseconds (from ``profileCfg``).
        ramp_end_time_us: Chirp ramp end time in microseconds (from ``profileCfg``).
        chirp_duration_us: Total chirp duration (idle + ramp end) in microseconds.
        num_adc_samples: Number of ADC samples per chirp (from ``profileCfg``).
        num_loops: Number of chirp loops per frame (from ``frameCfg``).
        frame_period_ms: Frame periodicity in milliseconds (from ``frameCfg``).
        fps: Frame rate in frames per second derived from ``frame_period_ms``.
        active_frame_us: Active chirp time per frame in microseconds.
        source_path: Optional filesystem path the profile was loaded from.
    """

    commands: tuple[str, ...]
    raw_text: str
    num_rx: int
    num_tx: int
    idle_time_us: float
    ramp_end_time_us: float
    chirp_duration_us: float
    num_adc_samples: int
    num_loops: int
    frame_period_ms: float
    fps: float
    active_frame_us: float
    source_path: Path | None = None

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return chirp and frame timing parameters as a JSON-serializable dictionary."""
        return {
            "num_rx": self.num_rx,
            "num_tx": self.num_tx,
            "idle_time_us": self.idle_time_us,
            "ramp_end_time_us": self.ramp_end_time_us,
            "chirp_duration_us": self.chirp_duration_us,
            "num_adc_samples": self.num_adc_samples,
            "num_loops": self.num_loops,
            "frame_period_ms": self.frame_period_ms,
            "fps": self.fps,
            "active_frame_us": self.active_frame_us,
        }


@dataclass
class RadarConfig:
    """Hardware, serial, timing, synchronization, and output settings for a radar device.

    Typically constructed via :func:`create_radar_config` or
    :func:`load_radar_config_from_toml`.
    """

    cfg_port: str = "COM4"
    data_port: str = "COM5"
    cfg_baudrate: int = 115200
    data_baudrate: int = 921600
    name: str = "iwr1843_front"
    profile: RadarProfile | None = None
    rtt_samples: int = 20
    rtt_sample_delay_s: float = 0.002
    cfg_timeout_s: float = 1.0
    data_timeout_s: float = 0.05
    sync_timeout_s: float = 1.0
    sync_interval_s: float = 2.0
    sync_burst_samples: int = 3
    startup_delay_estimate_us: float = 604.0
    default_start_lead_us: int = 200_000
    mss_clock_hz: float = _MSS_CLOCK_HZ
    dss_clock_hz: float = _DSS_CLOCK_HZ
    magic_word: bytes = _MAGIC_WORD
    tlv_detected_points: int = _TLV_DETECTED_POINTS
    max_packet_size: int = 65536
    cli_prompt: bytes = _DEFAULT_CLI_PROMPT
    trim_to_window: bool = False
    compressed: bool = False

    def __post_init__(self) -> None:
        """Validate serial, timing, and packet-parsing configuration parameters."""
        if not self.cfg_port or not str(self.cfg_port).strip():
            raise ValueError("cfg_port must be a non-empty string.")
        if not self.data_port or not str(self.data_port).strip():
            raise ValueError("data_port must be a non-empty string.")
        if self.cfg_baudrate <= 0:
            raise ValueError("cfg_baudrate must be positive.")
        if self.data_baudrate <= 0:
            raise ValueError("data_baudrate must be positive.")
        if self.rtt_samples <= 0:
            raise ValueError("rtt_samples must be positive.")
        if self.rtt_sample_delay_s < 0:
            raise ValueError("rtt_sample_delay_s must be non-negative.")
        if self.cfg_timeout_s <= 0:
            raise ValueError("cfg_timeout_s must be positive.")
        if self.data_timeout_s <= 0:
            raise ValueError("data_timeout_s must be positive.")
        if self.sync_timeout_s <= 0:
            raise ValueError("sync_timeout_s must be positive.")
        if self.sync_interval_s < 0:
            raise ValueError("sync_interval_s must be non-negative.")
        if self.sync_burst_samples <= 0:
            raise ValueError("sync_burst_samples must be positive.")
        if self.default_start_lead_us < 0:
            raise ValueError("default_start_lead_us must be non-negative.")
        if self.mss_clock_hz <= 0:
            raise ValueError("mss_clock_hz must be positive.")
        if self.dss_clock_hz <= 0:
            raise ValueError("dss_clock_hz must be positive.")
        if not self.magic_word:
            raise ValueError("magic_word must be non-empty bytes.")
        if self.max_packet_size < _HEADER_SIZE:
            raise ValueError(
                f"max_packet_size must be >= _HEADER_SIZE ({_HEADER_SIZE})."
            )
        if not self.cli_prompt:
            raise ValueError("cli_prompt must be non-empty bytes.")


@dataclass
class RecordingMetadata:
    """Acquisition, hardware, profile, and synchronization metadata for a recording.

    Stored separately from the ``.npz`` frame arrays as a formatted JSON file.

    Attributes:
        name: Human-readable radar unit identifier.
        cfg_port: Serial port used for the radar CLI/configuration UART.
        data_port: Serial port used for the radar binary data UART.
        cfg_baudrate: Baud rate used on ``cfg_port``.
        data_baudrate: Baud rate used on ``data_port``.
        profile_path: Source path string for the ``.cfg`` profile, or ``None``.
        label: Activity or session label attached to the recording.
        chirp_meta: Dictionary of chirp and frame timing parameters.
        start_us: Requested recording start time in Unix epoch microseconds.
        end_us: Scheduled recording end time in Unix epoch microseconds.
        first_frame_start_us: Computed timestamp of the first captured frame.
        duration_s: Requested recording duration in seconds.
        one_way_uart_delay_us: Estimated one-way UART delay in microseconds.
        sync_start_cycles: Firmware-reported ``SYNC_START_CYCLES`` count.
        startup_delay_us: Measured startup delay in microseconds.
        startup_delay_estimate_us: Configured startup delay estimate in microseconds.
        mss_clock_hz: MSS Cortex-R4F counter frequency in Hz.
        dss_clock_hz: DSS C674x TSCL counter frequency in Hz.
        total_frames: Total number of frames saved in the recording.
        dropped_frames: Missing frames inferred from sequence-number gaps.
        trimmed_to_window: Whether frames were trimmed to ``[start_us, end_us]``.
        sync_method: Timestamp alignment method used (``"sync_start_cycles"``,
            ``"dsp_sync_offset"``, or ``"dsp_sync_linear_fit"``).
        sync_anchors: Number of firmware ``sync`` anchor samples collected.
        estimated_dss_clock_hz: Fitted DSS TSCL clock frequency in Hz when
            ``sync`` anchors were used, or ``None`` otherwise.
        metadata_path: Path where the JSON metadata file was saved or loaded
            from, or ``None``.
    """

    name: str
    cfg_port: str
    data_port: str
    cfg_baudrate: int
    data_baudrate: int
    profile_path: str | None
    label: str
    chirp_meta: dict[str, Any]
    start_us: int
    end_us: int
    first_frame_start_us: int
    duration_s: float
    one_way_uart_delay_us: int
    sync_start_cycles: int
    startup_delay_us: float
    startup_delay_estimate_us: float
    mss_clock_hz: float
    dss_clock_hz: float
    total_frames: int
    dropped_frames: int
    trimmed_to_window: bool
    sync_method: str = "sync_start_cycles"
    sync_anchors: int = 0
    estimated_dss_clock_hz: float | None = None
    metadata_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return all metadata fields (excluding ``metadata_path``) as a JSON-serializable dict."""
        return {
            "name": self.name,
            "cfg_port": self.cfg_port,
            "data_port": self.data_port,
            "cfg_baudrate": self.cfg_baudrate,
            "data_baudrate": self.data_baudrate,
            "profile_path": self.profile_path,
            "label": self.label,
            "chirp_meta": self.chirp_meta,
            "start_us": self.start_us,
            "end_us": self.end_us,
            "first_frame_start_us": self.first_frame_start_us,
            "duration_s": self.duration_s,
            "one_way_uart_delay_us": self.one_way_uart_delay_us,
            "sync_start_cycles": self.sync_start_cycles,
            "startup_delay_us": self.startup_delay_us,
            "startup_delay_estimate_us": self.startup_delay_estimate_us,
            "mss_clock_hz": self.mss_clock_hz,
            "dss_clock_hz": self.dss_clock_hz,
            "total_frames": self.total_frames,
            "dropped_frames": self.dropped_frames,
            "trimmed_to_window": self.trimmed_to_window,
            "sync_method": self.sync_method,
            "sync_anchors": self.sync_anchors,
            "estimated_dss_clock_hz": self.estimated_dss_clock_hz,
        }

    def save(self, path: str | Path) -> Path:
        """Write this metadata object as formatted UTF-8 JSON to ``path``.

        Creates parent directories if needed, updates ``self.metadata_path``,
        and returns the resolved path.

        Args:
            path: Destination ``.json`` file path.

        Returns:
            :class:`Path` to the written JSON file.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        self.metadata_path = target
        return target

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        metadata_path: Path | None = None,
    ) -> RecordingMetadata:
        """Construct a :class:`RecordingMetadata` instance from a dictionary.

        Args:
            data: Dictionary containing the metadata fields.
            metadata_path: Optional source path to record on the instance.

        Returns:
            Constructed :class:`RecordingMetadata` instance.
        """
        return cls(
            name=str(data["name"]),
            cfg_port=str(data["cfg_port"]),
            data_port=str(data["data_port"]),
            cfg_baudrate=int(data["cfg_baudrate"]),
            data_baudrate=int(data["data_baudrate"]),
            profile_path=data["profile_path"],
            label=str(data["label"]),
            chirp_meta=dict(data["chirp_meta"]),
            start_us=int(data["start_us"]),
            end_us=int(data["end_us"]),
            first_frame_start_us=int(data["first_frame_start_us"]),
            duration_s=float(data["duration_s"]),
            one_way_uart_delay_us=int(data["one_way_uart_delay_us"]),
            sync_start_cycles=int(data["sync_start_cycles"]),
            startup_delay_us=float(data["startup_delay_us"]),
            startup_delay_estimate_us=float(data["startup_delay_estimate_us"]),
            mss_clock_hz=float(data["mss_clock_hz"]),
            dss_clock_hz=float(data["dss_clock_hz"]),
            total_frames=int(data["total_frames"]),
            dropped_frames=int(data["dropped_frames"]),
            trimmed_to_window=bool(data["trimmed_to_window"]),
            sync_method=str(data.get("sync_method", "sync_start_cycles")),
            sync_anchors=int(data.get("sync_anchors", 0)),
            estimated_dss_clock_hz=(
                float(data["estimated_dss_clock_hz"])
                if data.get("estimated_dss_clock_hz") is not None
                else None
            ),
            metadata_path=metadata_path,
        )

    @classmethod
    def load(cls, path: str | Path) -> RecordingMetadata:
        """Load a :class:`RecordingMetadata` instance from a JSON file.

        Args:
            path: Path to the ``.json`` metadata file.

        Returns:
            Loaded :class:`RecordingMetadata` instance with ``metadata_path`` set.
        """
        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))
        return cls.from_dict(data, metadata_path=source)


@dataclass
class RecordingResult:
    """In-memory and on-disk frame data for a completed radar recording.

    Points are packed in compressed-sparse-row style using ``points`` of shape
    ``(N_total_points, 4)`` and ``point_offsets`` of shape ``(N_frames + 1,)``
    so the saved ``.npz`` archive never requires ``dtype=object`` or pickle.

    Attributes:
        output_path: Path where the ``.npz`` file was saved, or ``None``.
        timestamps_us: ``int64`` frame timestamps in Unix epoch microseconds.
        frame_numbers: ``uint32`` firmware frame sequence numbers.
        num_points: ``uint32`` count of detected points per frame.
        points: ``float32`` array of shape ``(N_total_points, 4)`` storing
            ``(x, y, z, doppler)`` across all frames.
        point_offsets: ``int64`` array of shape ``(N_frames + 1,)`` giving the
            slice bounds ``[offset[i], offset[i + 1])`` in ``points`` for frame ``i``.
        label: Activity or session label attached to the recording.
        dropped_frames: Total number of missing frames inferred from gaps in
            ``frame_numbers``.
    """

    output_path: Path | None
    timestamps_us: np.ndarray
    frame_numbers: np.ndarray
    num_points: np.ndarray
    points: np.ndarray
    point_offsets: np.ndarray
    label: str
    dropped_frames: int

    @property
    def num_frames(self) -> int:
        """Return the total number of recorded frames."""
        return len(self.timestamps_us)

    def frame_points(self, index: int) -> np.ndarray:
        """Return the ``(M, 4)`` ``float32`` point array for frame ``index``.

        Supports standard negative indexing relative to ``num_frames``.

        Args:
            index: Zero-based frame index.

        Returns:
            View of shape ``(M, 4)`` with dtype ``float32`` containing
            ``(x, y, z, doppler)`` values for the requested frame.

        Raises:
            IndexError: If ``index`` is out of range.
        """
        n_frames = len(self.timestamps_us)
        if index < 0:
            index += n_frames
        if index < 0 or index >= n_frames:
            raise IndexError(f"Frame index {index} out of range for {n_frames} frames.")
        start = int(self.point_offsets[index])
        end = int(self.point_offsets[index + 1])
        return self.points[start:end]

    def iter_frames(self) -> Iterator[tuple[int, int, np.ndarray]]:
        """Iterate over recorded frames yielding ``(timestamp_us, frame_number, points)``."""
        for i in range(len(self.timestamps_us)):
            yield (
                int(self.timestamps_us[i]),
                int(self.frame_numbers[i]),
                self.frame_points(i),
            )


def _emit_status(
    message: str,
    on_status: Callable[[str], None] | None = None,
    level: int = logging.INFO,
) -> None:
    """Log a status message and optionally forward it to ``on_status``."""
    logger.log(level, "%s", message)
    if on_status is not None:
        on_status(message)


def now_us() -> int:
    """Return the current system Unix epoch time in integer microseconds."""
    return time.time_ns() // 1_000


def datetime_to_us(dt: datetime) -> int:
    """Convert a ``datetime`` object to Unix epoch time in integer microseconds.

    Args:
        dt: Datetime instance (timezone-aware recommended for unambiguous epoch
            conversion; naive datetimes use local system time per Python's
            ``datetime.timestamp()``).

    Returns:
        Unix epoch timestamp in integer microseconds.
    """
    return round(dt.timestamp() * 1_000_000)


def _parse_profile_text(
    profile_text: str, source_path: Path | None = None
) -> RadarProfile:
    """Parse raw TI mmWave ``.cfg`` profile text into a :class:`RadarProfile`.

    Extracts CLI commands (skipping blank lines, ``%`` comments,
    ``sensorStop``, and ``sensorStart``) and derives chirp/frame metadata from
    ``channelCfg``, ``profileCfg``, and ``frameCfg``.

    Args:
        profile_text: Text contents of a TI IWR1843 ``.cfg`` profile file.
        source_path: Optional source path to record on the returned profile.

    Returns:
        Parsed :class:`RadarProfile` instance.

    Raises:
        ValueError: If ``channelCfg``, ``profileCfg``, or ``frameCfg`` is
            missing or malformed.
    """
    commands: list[str] = []
    num_rx: int | None = None
    num_tx: int | None = None
    idle_time_us: float | None = None
    ramp_end_time_us: float | None = None
    num_adc_samples: int | None = None
    num_loops: int | None = None
    frame_period_ms: float | None = None

    for raw_line in profile_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        if line not in ("sensorStop", "sensorStart"):
            commands.append(line)

        parts = line.split()
        if parts[0] == "channelCfg":
            if len(parts) < 3:
                raise ValueError(f"Malformed channelCfg line: {line!r}")
            num_rx = int(parts[1]).bit_count()
            num_tx = int(parts[2]).bit_count()
        elif parts[0] == "profileCfg":
            if len(parts) < 11:
                raise ValueError(f"Malformed profileCfg line: {line!r}")
            idle_time_us = float(parts[2])
            ramp_end_time_us = float(parts[4])
            num_adc_samples = int(parts[10])
        elif parts[0] == "frameCfg":
            if len(parts) < 6:
                raise ValueError(f"Malformed frameCfg line: {line!r}")
            num_loops = int(parts[3])
            frame_period_ms = float(parts[5])

    missing: list[str] = []
    if num_rx is None or num_tx is None:
        missing.append("channelCfg")
    if idle_time_us is None or ramp_end_time_us is None or num_adc_samples is None:
        missing.append("profileCfg")
    if num_loops is None or frame_period_ms is None:
        missing.append("frameCfg")
    if missing:
        origin = f" in {source_path}" if source_path is not None else ""
        raise ValueError(
            f"Missing required radar cfg section(s){origin}: {', '.join(missing)}"
        )

    assert num_rx is not None and num_tx is not None
    assert (
        idle_time_us is not None
        and ramp_end_time_us is not None
        and num_adc_samples is not None
    )
    assert num_loops is not None and frame_period_ms is not None

    if frame_period_ms <= 0:
        raise ValueError(
            f"frameCfg frame_period_ms must be positive, got {frame_period_ms}."
        )

    chirp_duration_us = idle_time_us + ramp_end_time_us
    fps = round(1000.0 / frame_period_ms, 2)
    active_frame_us = round(chirp_duration_us * num_tx * num_loops, 3)

    return RadarProfile(
        commands=tuple(commands),
        raw_text=profile_text,
        num_rx=num_rx,
        num_tx=num_tx,
        idle_time_us=idle_time_us,
        ramp_end_time_us=ramp_end_time_us,
        chirp_duration_us=chirp_duration_us,
        num_adc_samples=num_adc_samples,
        num_loops=num_loops,
        frame_period_ms=frame_period_ms,
        fps=fps,
        active_frame_us=active_frame_us,
        source_path=source_path,
    )


def load_radar_profile(
    profile_path: str | Path,
    config: RadarConfig | None = None,
) -> RadarProfile:
    """Load and parse a TI IWR1843 ``.cfg`` profile file.

    When ``config`` is provided, the loaded :class:`RadarProfile` is also
    stored on ``config.profile``.

    Args:
        profile_path: Path to the radar ``.cfg`` profile file.
        config: Optional :class:`RadarConfig` instance to attach the loaded
            profile to.

    Returns:
        Parsed :class:`RadarProfile`.

    Raises:
        FileNotFoundError: If ``profile_path`` does not exist.
        ValueError: If required sections are missing or malformed.
    """
    path = Path(profile_path)
    profile_text = path.read_text(encoding="utf-8")
    profile = _parse_profile_text(profile_text, source_path=path)
    if config is not None:
        config.profile = profile
    return profile


def create_radar_config(
    cfg_port: str = "COM4",
    data_port: str = "COM5",
    cfg_baudrate: int = 115200,
    data_baudrate: int = 921600,
    name: str = "iwr1843_front",
    profile: RadarProfile | str | Path | None = None,
    rtt_samples: int = 20,
    rtt_sample_delay_s: float = 0.002,
    cfg_timeout_s: float = 1.0,
    data_timeout_s: float = 0.05,
    sync_timeout_s: float = 1.0,
    sync_interval_s: float = 2.0,
    sync_burst_samples: int = 3,
    startup_delay_estimate_us: float = 604.0,
    default_start_lead_us: int = 200_000,
    mss_clock_hz: float = _MSS_CLOCK_HZ,
    dss_clock_hz: float = _DSS_CLOCK_HZ,
    magic_word: bytes = _MAGIC_WORD,
    tlv_detected_points: int = _TLV_DETECTED_POINTS,
    max_packet_size: int = 65536,
    cli_prompt: bytes = _DEFAULT_CLI_PROMPT,
    trim_to_window: bool = False,
    compressed: bool = False,
) -> RadarConfig:
    """Create a validated :class:`RadarConfig` for radar recordings.

    Every hardware, serial, timing, synchronization, framing, and output option
    is exposed here so an external controller or GUI can configure the radar
    without editing module constants or TOML files.

    Args:
        cfg_port: Serial port name for the radar CLI/configuration UART.
        data_port: Serial port name for the radar binary data UART.
        cfg_baudrate: Baud rate for ``cfg_port``.
        data_baudrate: Baud rate for ``data_port``.
        name: Human-readable identifier for this radar unit.
        profile: Optional :class:`RadarProfile` or path to a ``.cfg`` file.
            If a path is passed, it is loaded immediately via
            :func:`load_radar_profile`.
        rtt_samples: Number of UART round-trip probes used to estimate delay.
        rtt_sample_delay_s: Pause between consecutive RTT probes in seconds.
        cfg_timeout_s: Read timeout for ``cfg_port`` in seconds.
        data_timeout_s: Read timeout for ``data_port`` in seconds.
        sync_timeout_s: Maximum wait for ``SYNC_START_CYCLES`` after start.
        sync_interval_s: Seconds between periodic firmware ``sync`` CLI queries
            during recording (``0`` disables periodic mid-recording queries).
        sync_burst_samples: Number of consecutive ``sync`` CLI queries per
            sync burst (keeps the lowest-RTT sample).
        startup_delay_estimate_us: Estimated microseconds between sending
            ``sensorStart`` and the first frame trigger.
        default_start_lead_us: Default lead time in microseconds when
            ``start_us`` is omitted in :func:`record`.
        mss_clock_hz: MSS Cortex-R4F counter frequency in Hz.
        dss_clock_hz: DSS C674x TSCL counter frequency in Hz.
        magic_word: Packet sync marker bytes preceding each radar header.
        tlv_detected_points: TLV type identifier for detected point clouds.
        max_packet_size: Upper bound on accepted packet byte length.
        cli_prompt: Expected CLI prompt bytes returned by the radar firmware.
        trim_to_window: Default flag controlling whether frames outside
            ``[start_us, end_us]`` are discarded after timestamping.
        compressed: Default flag controlling whether ``.npz`` files use zlib
            compression (``np.savez_compressed`` vs ``np.savez``).

    Returns:
        Validated :class:`RadarConfig` instance.
    """
    loaded_profile: RadarProfile | None
    if isinstance(profile, (str, Path)):
        loaded_profile = load_radar_profile(profile)
    else:
        loaded_profile = profile

    return RadarConfig(
        cfg_port=cfg_port,
        data_port=data_port,
        cfg_baudrate=cfg_baudrate,
        data_baudrate=data_baudrate,
        name=name,
        profile=loaded_profile,
        rtt_samples=rtt_samples,
        rtt_sample_delay_s=rtt_sample_delay_s,
        cfg_timeout_s=cfg_timeout_s,
        data_timeout_s=data_timeout_s,
        sync_timeout_s=sync_timeout_s,
        sync_interval_s=sync_interval_s,
        sync_burst_samples=sync_burst_samples,
        startup_delay_estimate_us=startup_delay_estimate_us,
        default_start_lead_us=default_start_lead_us,
        mss_clock_hz=mss_clock_hz,
        dss_clock_hz=dss_clock_hz,
        magic_word=magic_word,
        tlv_detected_points=tlv_detected_points,
        max_packet_size=max_packet_size,
        cli_prompt=cli_prompt,
        trim_to_window=trim_to_window,
        compressed=compressed,
    )


def load_radar_config_from_toml(
    toml_path: str | Path = Path("radar_config.toml"),
    load_profile: bool = True,
) -> RadarConfig:
    """Load a :class:`RadarConfig` (and optionally its ``.cfg`` profile) from TOML.

    Reads the ``[radar]`` section if present, otherwise uses the top-level
    table. Accepts either ``profile_path`` or ``profile_cfg`` for the path to
    the radar ``.cfg`` profile file; relative paths are resolved against the
    TOML file's parent directory first, falling back to the current working
    directory.

    Args:
        toml_path: Path to the TOML configuration file.
        load_profile: If ``True`` and a profile path is set in the TOML file,
            load the ``.cfg`` file into ``RadarConfig.profile``.

    Returns:
        Configured :class:`RadarConfig` instance.
    """
    path = Path(toml_path)
    with path.open("rb") as f:
        raw = tomllib.load(f)
    cfg = raw.get("radar", raw)

    kwargs: dict[str, Any] = {}
    passthrough_keys = (
        "cfg_port",
        "data_port",
        "name",
        "cfg_baudrate",
        "data_baudrate",
        "rtt_samples",
        "rtt_sample_delay_s",
        "cfg_timeout_s",
        "data_timeout_s",
        "sync_timeout_s",
        "sync_interval_s",
        "sync_burst_samples",
        "startup_delay_estimate_us",
        "default_start_lead_us",
        "mss_clock_hz",
        "dss_clock_hz",
        "tlv_detected_points",
        "max_packet_size",
        "trim_to_window",
        "compressed",
    )
    for key in passthrough_keys:
        if key in cfg:
            kwargs[key] = cfg[key]

    if "cfg_baudrate" in kwargs:
        kwargs["cfg_baudrate"] = int(kwargs["cfg_baudrate"])
    if "data_baudrate" in kwargs:
        kwargs["data_baudrate"] = int(kwargs["data_baudrate"])
    if "rtt_samples" in kwargs:
        kwargs["rtt_samples"] = int(kwargs["rtt_samples"])
    if "sync_burst_samples" in kwargs:
        kwargs["sync_burst_samples"] = int(kwargs["sync_burst_samples"])
    if "default_start_lead_us" in kwargs:
        kwargs["default_start_lead_us"] = int(kwargs["default_start_lead_us"])
    if "tlv_detected_points" in kwargs:
        kwargs["tlv_detected_points"] = int(kwargs["tlv_detected_points"])
    if "max_packet_size" in kwargs:
        kwargs["max_packet_size"] = int(kwargs["max_packet_size"])

    if "magic_word" in cfg and isinstance(cfg["magic_word"], (bytes, bytearray)):
        kwargs["magic_word"] = bytes(cfg["magic_word"])
    if "cli_prompt" in cfg:
        prompt = cfg["cli_prompt"]
        kwargs["cli_prompt"] = (
            prompt.encode("ascii") if isinstance(prompt, str) else bytes(prompt)
        )

    radar_config = create_radar_config(**kwargs)

    raw_profile_path = cfg.get("profile_path", cfg.get("profile_cfg"))
    if load_profile and raw_profile_path is not None:
        profile_path = Path(raw_profile_path)
        if not profile_path.is_absolute():
            candidate = path.parent / profile_path
            if candidate.exists():
                profile_path = candidate
        load_radar_profile(profile_path, config=radar_config)

    return radar_config


class _PacketReader(threading.Thread):
    """Background daemon thread that drains the UART data port into complete TLV packets.

    Each extracted packet is stored in ``self.packets`` as a
    ``(host_arrival_us, raw_packet_bytes)`` tuple.
    """

    def __init__(
        self,
        ser: serial.Serial,
        magic_word: bytes = _MAGIC_WORD,
        max_packet_size: int = 65536,
    ) -> None:
        """Initialize the packet reader thread.

        Args:
            ser: Open serial connection for the radar data UART.
            magic_word: Sync marker bytes indicating the start of a packet.
            max_packet_size: Maximum valid packet length in bytes.
        """
        super().__init__(daemon=True)
        self.ser = ser
        self.magic_word = magic_word
        self.max_packet_size = max_packet_size
        self.stop_event = threading.Event()
        self.packets: list[tuple[int, bytes]] = []

    def run(self) -> None:
        """Continuously read serial chunks and frame complete radar packets."""
        buf = bytearray()
        magic_len = len(self.magic_word)
        tail_keep = max(magic_len - 1, 0)

        while not self.stop_event.is_set():
            chunk = self.ser.read(self.ser.in_waiting or 1)
            if not chunk:
                continue
            # Keep bytes across reads because a packet may arrive in multiple chunks.
            ts_us = now_us()
            buf.extend(chunk)

            while True:
                idx = buf.find(self.magic_word)
                if idx == -1:
                    # Preserve a possible partial magic word at the end of the buffer.
                    if tail_keep > 0 and len(buf) > tail_keep:
                        del buf[:-tail_keep]
                    elif tail_keep == 0:
                        buf.clear()
                    break
                if idx > 0:
                    # Discard noise preceding the next packet boundary.
                    del buf[:idx]
                if len(buf) < _HEADER_SIZE:
                    break

                # The packet length field is at byte offset 12 in the radar header.
                total_len = struct.unpack_from("<I", buf, 12)[0]
                if total_len < _HEADER_SIZE or total_len > self.max_packet_size:
                    # Skip past this candidate marker and search for a valid header.
                    del buf[: max(magic_len, 1)]
                    continue
                if len(buf) < total_len:
                    break

                # Store complete packets; any following packet remains in the buffer.
                self.packets.append((ts_us, bytes(buf[:total_len])))
                del buf[:total_len]

    def stop(self, timeout_s: float = 1.0) -> None:
        """Signal the reader loop to stop and wait for the thread to exit.

        Args:
            timeout_s: Maximum time in seconds to wait for thread termination.
        """
        self.stop_event.set()
        self.join(timeout=timeout_s)


def _send_profile(
    cfg_ser: serial.Serial,
    profile: RadarProfile,
    config: RadarConfig,
) -> None:
    """Send chirp profile commands from ``profile`` to the CLI UART port.

    Stops the sensor first and sends each command line individually without
    issuing ``sensorStart``.

    Args:
        cfg_ser: Open serial connection for the radar CLI port.
        profile: Loaded radar profile containing cleaned CLI commands.
        config: Radar configuration specifying the expected CLI prompt.

    Raises:
        RadarError: If the radar firmware responds with ``Error`` to a command.
    """
    cfg_ser.write(b"sensorStop\n")
    time.sleep(_STOP_SETTLE_S)
    cfg_ser.reset_input_buffer()

    for line in profile.commands:
        cfg_ser.write((line + "\n").encode("ascii"))
        resp = cfg_ser.read_until(config.cli_prompt).decode("ascii", errors="ignore")
        if "Error" in resp:
            raise RadarError(f"Radar error on '{line}': {resp.strip()}")


def _measure_one_way_delay_us(
    cfg_ser: serial.Serial,
    samples: int = 20,
    sample_delay_s: float = 0.002,
    cli_prompt: bytes = _DEFAULT_CLI_PROMPT,
) -> int:
    """Estimate one-way UART delay in microseconds via median CLI round-trip time.

    Args:
        cfg_ser: Open serial connection for the radar CLI port.
        samples: Number of newline round-trip probes to execute.
        sample_delay_s: Sleep duration between probes in seconds.
        cli_prompt: CLI prompt bytes marking completion of each probe response.

    Returns:
        Estimated one-way UART delay in integer microseconds.

    Raises:
        RadarError: If no valid RTT responses are received.
    """
    cfg_ser.reset_input_buffer()
    cfg_ser.write(b"\n")
    cfg_ser.read_until(cli_prompt)

    rtts: list[int] = []
    for _ in range(samples):
        t0 = time.time_ns()
        cfg_ser.write(b"\n")
        resp = cfg_ser.read_until(cli_prompt)
        t1 = time.time_ns()
        if cli_prompt in resp:
            rtts.append((t1 - t0) // 1_000)
        if sample_delay_s > 0:
            time.sleep(sample_delay_s)

    if not rtts:
        raise RadarError("Failed to measure UART RTT on CFG port.")
    return int(np.median(rtts)) // 2


def _read_sync_start_cycles(cfg_ser: serial.Serial, timeout_s: float = 1.0) -> int:
    """Read the firmware-reported ``SYNC_START_CYCLES`` value after ``sensorStart``.

    Args:
        cfg_ser: Open serial connection for the radar CLI port.
        timeout_s: Maximum time in seconds to wait for the marker.

    Returns:
        Elapsed 200 MHz MSS R4F cycles between ``sensorStart`` and the first
        frame trigger.

    Raises:
        TimeoutError: If ``SYNC_START_CYCLES`` is not received within ``timeout_s``.
    """
    deadline = time.monotonic() + timeout_s
    buf = ""
    while time.monotonic() < deadline:
        chunk = cfg_ser.read(cfg_ser.in_waiting or 1).decode("ascii", errors="ignore")
        if chunk:
            buf += chunk
            match = re.search(r"SYNC_START_CYCLES\s+(\d+)", buf)
            if match:
                return int(match.group(1))
    raise TimeoutError(
        f"Timed out waiting for SYNC_START_CYCLES on CFG port. Buffer: {buf!r}"
    )


def _query_dsp_sync(
    cfg_ser: serial.Serial,
    seq: int,
    timeout_s: float = 1.0,
    cli_prompt: bytes = _DEFAULT_CLI_PROMPT,
) -> dict[str, Any] | None:
    """Send ``sync <seq>`` over the CFG port and parse the DSP cycle response.

    Args:
        cfg_ser: Open serial connection for the radar CLI port.
        seq: Sequence identifier echoed back by the firmware.
        timeout_s: Maximum time in seconds to wait for a response.
        cli_prompt: Expected CLI prompt bytes terminating each command reply.

    Returns:
        Dictionary containing host round-trip timestamps and DSS cycle counts,
        or ``None`` if the firmware does not recognize the ``sync`` command.

    Raises:
        RadarError: If the firmware replies with an error message.
        TimeoutError: If no matching response arrives within ``timeout_s``.
    """
    prompt_text = cli_prompt.decode("ascii", errors="ignore")
    cfg_ser.reset_input_buffer()
    cmd = f"sync {seq}\n".encode("ascii")
    t0_ns = time.time_ns()
    cfg_ser.write(cmd)

    deadline = time.monotonic() + timeout_s
    pattern = re.compile(rf"SYNC\s+{seq}\s+(\d+)\s+(\d+)")
    buf = ""

    while time.monotonic() < deadline:
        line = cfg_ser.read_until(b"\n").decode("ascii", errors="ignore")
        if not line:
            continue
        buf += line
        match = pattern.search(line)
        if match:
            t1_ns = time.time_ns()
            if prompt_text not in line[match.end() :]:
                cfg_ser.read_until(cli_prompt)
            t0_us = t0_ns // 1_000
            t1_us = t1_ns // 1_000
            return {
                "seq": seq,
                "t0_us": t0_us,
                "t1_us": t1_us,
                "sync_us": (t0_us + t1_us) / 2.0,
                "rtt_us": t1_us - t0_us,
                "dss_rx_cycles": int(match.group(1)),
                "dss_reply_cycles": int(match.group(2)),
            }
        if "not recognized as a CLI command" in line:
            if prompt_text not in line:
                cfg_ser.read_until(cli_prompt)
            return None
        if "Error" in line:
            if prompt_text not in line:
                cfg_ser.read_until(cli_prompt)
            raise RadarError(f"Radar error on 'sync {seq}': {buf.strip()}")
        if prompt_text in line:
            return None

    raise TimeoutError(f"Timed out waiting for SYNC {seq} on CFG port. Buffer: {buf!r}")


def _sample_dsp_sync_burst(
    cfg_ser: serial.Serial,
    next_seq: int,
    samples: int = 3,
    timeout_s: float = 1.0,
    cli_prompt: bytes = _DEFAULT_CLI_PROMPT,
) -> tuple[dict[str, Any] | None, int]:
    """Run ``samples`` firmware ``sync`` queries and return the lowest-RTT sample.

    Args:
        cfg_ser: Open serial connection for the radar CLI port.
        next_seq: Starting sequence number for the burst.
        samples: Number of consecutive ``sync`` queries to execute.
        timeout_s: Per-query timeout in seconds.
        cli_prompt: Expected CLI prompt bytes terminating each command reply.

    Returns:
        Tuple ``(best_sample, next_seq)`` where ``best_sample`` is ``None`` if
        the firmware does not support ``sync``.
    """
    best: dict[str, Any] | None = None
    seq = next_seq
    for _ in range(samples):
        sample = _query_dsp_sync(
            cfg_ser, seq, timeout_s=timeout_s, cli_prompt=cli_prompt
        )
        seq += 1
        if sample is None:
            return None, seq
        if best is None or sample["rtt_us"] < best["rtt_us"]:
            best = sample
    return best, seq


def _parse_packet(
    pkt: bytes,
    tlv_detected_points: int = _TLV_DETECTED_POINTS,
) -> tuple[int, int, np.ndarray]:
    """Parse a single radar binary packet into frame header info and detected points.

    Args:
        pkt: Raw complete radar packet bytes starting with the magic word.
        tlv_detected_points: TLV type identifier for detected point clouds.

    Returns:
        Tuple ``(frame_number, dsp_cpu_cycles, points)`` where ``points`` is a
        ``float32`` array of shape ``(num_points, 4)`` containing
        ``(x, y, z, doppler)``.

    Raises:
        ValueError: If ``pkt`` is shorter than ``_HEADER_SIZE``.
    """
    if len(pkt) < _HEADER_SIZE:
        raise ValueError(
            f"Packet too short ({len(pkt)} bytes < _HEADER_SIZE {_HEADER_SIZE})."
        )

    _, _, _, _, frame_num, cpu_cycles, num_obj, num_tlvs, _ = struct.unpack_from(
        _HEADER_FMT, pkt, 0
    )
    offset = _HEADER_SIZE
    pts = np.empty((0, 4), dtype=np.float32)

    for _ in range(num_tlvs):
        if offset + _TLV_HEADER_SIZE > len(pkt):
            break
        tlv_type, tlv_len = struct.unpack_from(_TLV_HEADER_FMT, pkt, offset)
        offset += _TLV_HEADER_SIZE
        if offset + tlv_len > len(pkt):
            break
        if tlv_type == tlv_detected_points and num_obj > 0:
            expected_bytes = num_obj * 16
            if tlv_len >= expected_bytes:
                pts = (
                    np.frombuffer(pkt[offset : offset + expected_bytes], dtype="<f4")
                    .reshape(num_obj, 4)
                    .copy()
                )
        offset += tlv_len

    return int(frame_num), int(cpu_cycles), pts


def _unwrap_cycle_counts(
    cycles: np.ndarray,
    approx_times_us: np.ndarray | None = None,
    nominal_hz: float = _DSS_CLOCK_HZ,
) -> np.ndarray:
    """Unwrap 32-bit wrapping DSP cycle counters into a monotonic ``uint64`` array.

    When ``approx_times_us`` is provided, uses host arrival times to guide
    unwrapping across gaps longer than one 32-bit wrap period (~7.16 s).

    Args:
        cycles: 1-D sequence or array of raw 32-bit DSP frame-start cycle counts.
        approx_times_us: Optional 1-D array of approximate host arrival times in
            microseconds aligned with ``cycles``.
        nominal_hz: Nominal DSP TSCL clock frequency in Hz.

    Returns:
        Monotonic 1-D ``uint64`` array with 32-bit wraparounds unwrapped.
    """
    raw = np.asarray(cycles, dtype=np.uint64)
    if raw.size == 0:
        return raw.copy()

    if approx_times_us is None:
        unwrapped = np.zeros_like(raw)
        unwrapped[0] = raw[0]
        offset = np.uint64(0)
        wrap_step = np.uint64(1 << 32)
        for i in range(1, len(raw)):
            if raw[i] < raw[i - 1]:
                offset += wrap_step
            unwrapped[i] = raw[i] + offset
        return unwrapped

    wrap = 1 << 32
    half_wrap = wrap // 2
    ticks_per_us = nominal_hz / 1_000_000.0
    times = np.asarray(approx_times_us, dtype=np.float64)

    unwrapped = np.zeros(len(raw), dtype=np.uint64)
    unwrapped[0] = raw[0]
    for i in range(1, len(raw)):
        c_exp = int(unwrapped[i - 1]) + round(
            float(times[i] - times[i - 1]) * ticks_per_us
        )
        delta = (int(raw[i]) - c_exp) % wrap
        if delta >= half_wrap:
            delta -= wrap
        unwrapped[i] = np.uint64(c_exp + delta)
    return unwrapped


def _reestimate_timestamps_from_sync(
    frame_cycles_unwrapped: np.ndarray,
    pkt_times_us: np.ndarray,
    sync_points: Sequence[dict[str, Any]],
    nominal_hz: float = _DSS_CLOCK_HZ,
) -> tuple[np.ndarray, float, str]:
    """Map unwrapped DSP frame cycles to Unix epoch microseconds using ``sync`` anchors.

    Fits a linear clock model when at least two anchors span at least 1.0 s and
    the fitted frequency stays within ``_SYNC_DRIFT_TOLERANCE`` of
    ``nominal_hz``; otherwise applies the nominal clock rate with a mean offset.

    Args:
        frame_cycles_unwrapped: 1-D ``uint64`` array of unwrapped frame-start
            DSP cycle counts.
        pkt_times_us: 1-D array of approximate host packet arrival times in
            microseconds.
        sync_points: Non-empty sequence of anchor dicts returned by
            :func:`_query_dsp_sync`.
        nominal_hz: Nominal DSP TSCL clock frequency in Hz.

    Returns:
        Tuple ``(timestamps_us, estimated_dss_hz, sync_method)``.
    """
    wrap = 1 << 32
    half_wrap = wrap // 2
    ticks_per_us = nominal_hz / 1_000_000.0

    anchor_cycles: list[float] = []
    anchor_times: list[float] = []
    for sp in sync_points:
        span_cycles = (sp["dss_reply_cycles"] - sp["dss_rx_cycles"]) & 0xFFFFFFFF
        sync_c32 = (sp["dss_rx_cycles"] + span_cycles // 2) & 0xFFFFFFFF
        nearest_idx = int(np.argmin(np.abs(pkt_times_us - sp["sync_us"])))
        c_exp = int(frame_cycles_unwrapped[nearest_idx]) + round(
            (sp["sync_us"] - float(pkt_times_us[nearest_idx])) * ticks_per_us
        )
        delta = (sync_c32 - c_exp) % wrap
        if delta >= half_wrap:
            delta -= wrap
        anchor_cycles.append(float(c_exp + delta))
        anchor_times.append(float(sp["sync_us"]))

    c_arr = np.array(anchor_cycles, dtype=np.float64)
    t_arr = np.array(anchor_times, dtype=np.float64)
    c_ref = float(c_arr[0])
    t_ref = float(t_arr[0])
    dc = c_arr - c_ref
    dt = t_arr - t_ref

    span_s = float(np.max(t_arr) - np.min(t_arr)) / 1_000_000.0
    if len(sync_points) >= 2 and span_s >= 1.0:
        dc_mean = float(np.mean(dc))
        dt_mean = float(np.mean(dt))
        denom = float(np.sum((dc - dc_mean) ** 2))
        if denom > 0.0:
            slope_us_per_cycle = float(np.sum((dc - dc_mean) * (dt - dt_mean)) / denom)
            if slope_us_per_cycle > 0.0:
                fitted_hz = 1_000_000.0 / slope_us_per_cycle
                if abs(fitted_hz - nominal_hz) / nominal_hz < _SYNC_DRIFT_TOLERANCE:
                    intercept_us = t_ref + dt_mean - slope_us_per_cycle * dc_mean
                    timestamps_us = np.round(
                        intercept_us
                        + (frame_cycles_unwrapped.astype(np.float64) - c_ref)
                        * slope_us_per_cycle
                    ).astype(np.int64)
                    return timestamps_us, fitted_hz, "dsp_sync_linear_fit"

    slope_us_per_cycle = 1_000_000.0 / nominal_hz
    offset_us = float(np.mean(t_arr - dc * slope_us_per_cycle))
    timestamps_us = np.round(
        offset_us
        + (frame_cycles_unwrapped.astype(np.float64) - c_ref) * slope_us_per_cycle
    ).astype(np.int64)
    return timestamps_us, nominal_hz, "dsp_sync_offset"


def _compute_frame_timestamps_us(
    parsed: Sequence[tuple[int, int, np.ndarray]],
    fire_us: int,
    one_way_us: int,
    startup_delay_us: float,
    frame_period_ms: float,
    dss_clock_hz: float = _DSS_CLOCK_HZ,
) -> tuple[np.ndarray, float]:
    """Compute Unix epoch microsecond timestamps for parsed radar frames.

    Anchors Frame 1 at ``fire_us + one_way_us + startup_delay_us`` and shifts
    if earlier frames were dropped. Relative spacing uses the unwrapped 600 MHz
    DSP frame-start cycle counter.

    Args:
        parsed: Non-empty sequence of ``(frame_number, cpu_cycles, points)`` tuples.
        fire_us: Host Unix epoch microseconds when ``sensorStart`` was sent.
        one_way_us: Estimated one-way UART delay in microseconds.
        startup_delay_us: Firmware-reported delay between ``sensorStart`` and
            Frame 1 trigger in microseconds.
        frame_period_ms: Frame periodicity in milliseconds.
        dss_clock_hz: DSP TSCL clock frequency in Hz.

    Returns:
        Tuple ``(timestamps_us, first_frame_start_us)`` where ``timestamps_us``
        is a 1-D ``int64`` array of per-frame timestamps.

    Raises:
        ValueError: If ``parsed`` is empty.
    """
    if not parsed:
        raise ValueError("Cannot compute timestamps for an empty frame sequence.")

    cycles = np.array([p[1] for p in parsed], dtype=np.uint64)
    unwrapped = _unwrap_cycle_counts(cycles)

    first_frame_num = parsed[0][0]
    frame_period_us = frame_period_ms * 1_000.0
    first_frame_start_us = (
        fire_us
        + one_way_us
        + startup_delay_us
        + (first_frame_num - 1) * frame_period_us
    )

    timestamps_us = np.round(
        first_frame_start_us
        + (unwrapped - unwrapped[0]).astype(np.float64) * 1_000_000.0 / dss_clock_hz
    ).astype(np.int64)
    return timestamps_us, float(first_frame_start_us)


def _resolve_output_path(
    output_path: str | Path,
    default_filename: str = "radar.npz",
) -> Path:
    """Normalize an output path so it always points to a ``.npz`` file.

    - If ``output_path`` is an existing directory, appends ``default_filename``.
    - If ``output_path`` does not end with ``.npz``, appends ``.npz``.
    - Otherwise returns ``Path(output_path)`` unchanged.

    Args:
        output_path: Target file path or existing directory path.
        default_filename: Filename used when ``output_path`` is a directory.

    Returns:
        Resolved :class:`Path` ending in ``.npz``.
    """
    path = Path(output_path)
    if path.exists() and path.is_dir():
        return path / default_filename
    if path.suffix.lower() != ".npz":
        return Path(f"{path}.npz")
    return path


def _resolve_metadata_path(
    npz_path: str | Path,
    metadata_path: str | Path | None = None,
) -> Path:
    """Resolve the path for the ``.json`` metadata file.

    - When ``metadata_path`` is ``None``, places a ``.json`` file next to
      ``npz_path`` using the same stem.
    - When ``metadata_path`` is an existing directory, places
      ``<npz_stem>.json`` inside that directory.
    - When ``metadata_path`` does not end with ``.json``, appends ``.json``.
    - Otherwise returns ``Path(metadata_path)`` unchanged.

    Args:
        npz_path: Path to the associated ``.npz`` recording file.
        metadata_path: Optional explicit metadata file path or directory.

    Returns:
        Resolved :class:`Path` ending in ``.json``.
    """
    default_name = Path(npz_path).with_suffix(".json").name
    if metadata_path is None:
        return Path(npz_path).with_suffix(".json")
    path = Path(metadata_path)
    if path.exists() and path.is_dir():
        return path / default_name
    if path.suffix.lower() != ".json":
        return Path(f"{path}.json")
    return path


def _save_metadata_json(
    metadata: RecordingMetadata,
    metadata_path: str | Path,
) -> Path:
    """Save a :class:`RecordingMetadata` instance as formatted UTF-8 JSON.

    Appends ``.json`` if ``metadata_path`` does not already end with ``.json``.

    Args:
        metadata: :class:`RecordingMetadata` instance to serialize.
        metadata_path: Destination ``.json`` file path.

    Returns:
        :class:`Path` to the written JSON file.
    """
    path = Path(metadata_path)
    if path.suffix.lower() != ".json":
        path = Path(f"{path}.json")
    return metadata.save(path)


def load_metadata_json(metadata_path: str | Path) -> RecordingMetadata:
    """Load a :class:`RecordingMetadata` instance from a ``.json`` file.

    Args:
        metadata_path: Path to the ``.json`` metadata file.

    Returns:
        Loaded :class:`RecordingMetadata` instance.
    """
    return RecordingMetadata.load(metadata_path)


def _compute_dropped_frames(frame_numbers: np.ndarray) -> int:
    """Compute missing frame count from positive gaps in sequence numbers."""
    if len(frame_numbers) <= 1:
        return 0
    diffs = np.diff(frame_numbers.astype(np.int64))
    return int(np.sum(np.maximum(diffs - 1, 0)))


def _save_recording_npz(
    output_path: str | Path,
    timestamps_us: np.ndarray,
    frame_numbers: np.ndarray,
    points_per_frame: Sequence[np.ndarray],
    label: str = "",
    compressed: bool = False,
) -> RecordingResult:
    """Save recorded radar frames to a pickle-free ``.npz`` archive.

    Stores ragged per-frame ``(M, 4)`` point clouds as a flat ``points`` array
    plus ``point_offsets`` index bounds so loading works cleanly with
    ``np.load(path, allow_pickle=False)``.

    Args:
        output_path: Destination ``.npz`` file path (or existing directory).
        timestamps_us: 1-D ``int64`` array of frame timestamps (microseconds).
        frame_numbers: 1-D ``uint32`` array of firmware frame numbers.
        points_per_frame: Sequence of ``(M, 4)`` point arrays, one per frame.
        label: Optional activity/session label string.
        compressed: If ``True``, write with ``np.savez_compressed``; otherwise
            use ``np.savez``.

    Returns:
        :class:`RecordingResult` describing the saved frame arrays.
    """
    resolved_path = _resolve_output_path(output_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    ts_arr = np.asarray(timestamps_us, dtype=np.int64)
    fnum_arr = np.asarray(frame_numbers, dtype=np.uint32)
    clean_label = str(label)

    if len(ts_arr) != len(fnum_arr) or len(ts_arr) != len(points_per_frame):
        raise ValueError(
            "timestamps_us, frame_numbers, and points_per_frame must have the same length."
        )

    normalized_frames: list[np.ndarray] = []
    counts = np.zeros(len(points_per_frame), dtype=np.uint32)
    offsets = np.zeros(len(points_per_frame) + 1, dtype=np.int64)

    running = 0
    for i, pts in enumerate(points_per_frame):
        arr = np.asarray(pts, dtype=np.float32)
        if arr.size == 0:
            arr = np.empty((0, 4), dtype=np.float32)
        else:
            arr = arr.reshape(-1, 4)
        normalized_frames.append(arr)
        counts[i] = len(arr)
        running += len(arr)
        offsets[i + 1] = running

    if running > 0:
        flat_points = np.concatenate(normalized_frames, axis=0).astype(
            np.float32, copy=False
        )
    else:
        flat_points = np.empty((0, 4), dtype=np.float32)

    dropped = _compute_dropped_frames(fnum_arr)

    saver = np.savez_compressed if compressed else np.savez
    saver(
        resolved_path,
        timestamps_us=ts_arr,
        frame_numbers=fnum_arr,
        num_points=counts,
        points=flat_points,
        point_offsets=offsets,
        label=np.array(clean_label),
    )

    return RecordingResult(
        output_path=resolved_path,
        timestamps_us=ts_arr,
        frame_numbers=fnum_arr,
        num_points=counts,
        points=flat_points,
        point_offsets=offsets,
        label=clean_label,
        dropped_frames=dropped,
    )


def load_recording_npz(npz_path: str | Path) -> RecordingResult:
    """Load recorded radar frame arrays from an ``.npz`` file.

    Reads arrays with ``allow_pickle=False`` and computes ``dropped_frames``
    from sequence-number gaps.

    Args:
        npz_path: Path to the ``.npz`` recording file.

    Returns:
        Reconstructed :class:`RecordingResult`.
    """
    path = Path(npz_path)

    with np.load(path, allow_pickle=False) as data:
        timestamps_us = np.asarray(data["timestamps_us"], dtype=np.int64)
        frame_numbers = np.asarray(data["frame_numbers"], dtype=np.uint32)
        num_points = np.asarray(data["num_points"], dtype=np.uint32)
        points = np.asarray(data["points"], dtype=np.float32)
        point_offsets = np.asarray(data["point_offsets"], dtype=np.int64)
        label = str(data["label"].item())

    dropped = _compute_dropped_frames(frame_numbers)

    return RecordingResult(
        output_path=path,
        timestamps_us=timestamps_us,
        frame_numbers=frame_numbers,
        num_points=num_points,
        points=points,
        point_offsets=point_offsets,
        label=label,
        dropped_frames=dropped,
    )


def record(
    config: RadarConfig,
    output_path: str | Path,
    duration_s: float,
    start_us: int | datetime | None = None,
    profile: RadarProfile | None = None,
    label: str = "",
    compressed: bool | None = None,
    metadata_path: str | Path | None = None,
    on_status: Callable[[str], None] | None = None,
) -> tuple[RecordingResult, RecordingMetadata]:
    """Record synchronized radar frames for ``duration_s`` starting at ``start_us``.

    Opens both UART ports, pushes the ``.cfg`` profile, calibrates one-way UART
    delay, waits until the scheduled trigger time, captures TLV point cloud
    packets for ``duration_s`` seconds, computes microsecond timestamps from
    firmware cycle counters, and saves arrays to ``.npz`` with metadata in a
    separate ``.json`` file.

    Args:
        config: :class:`RadarConfig` returned by :func:`create_radar_config` or
            :func:`load_radar_config_from_toml`.
        output_path: Destination ``.npz`` file path (or existing directory).
        duration_s: Recording duration in seconds (must be positive).
        start_us: Scheduled start time as Unix epoch microseconds (``int``),
            a ``datetime`` object, or ``None`` to start after
            ``config.default_start_lead_us``.
        profile: Optional :class:`RadarProfile` overriding ``config.profile``.
        label: Optional label string stored inside the recording archive.
        compressed: Optional override for ``config.compressed``.
        metadata_path: Optional path (or existing directory) for the ``.json``
            metadata file. Defaults next to ``output_path``.
        on_status: Optional callback receiving human-readable status messages.

    Returns:
        Tuple ``(result, metadata)`` containing the saved
        :class:`RecordingResult` and :class:`RecordingMetadata`.

    Raises:
        ValueError: If ``duration_s <= 0`` or no radar profile is available.
        RadarError: If ``start_us`` is in the past, RTT calibration fails, the
            radar reports a config error, or no frames are captured.
        TimeoutError: If ``SYNC_START_CYCLES`` is not received before timeout.
    """
    if duration_s <= 0:
        raise ValueError(f"duration_s must be positive, got {duration_s}.")

    active_profile = profile if profile is not None else config.profile
    if active_profile is None:
        raise ValueError(
            "No RadarProfile configured. Call load_radar_profile(..., config=config) "
            "or pass profile= to create_radar_config()/record()."
        )

    use_compression = config.compressed if compressed is None else compressed
    clean_label = label.strip() if label is not None else ""

    cfg_ser: serial.Serial | None = None
    data_ser: serial.Serial | None = None
    reader: _PacketReader | None = None
    sensor_started = False

    try:
        cfg_ser = serial.Serial(
            config.cfg_port,
            baudrate=config.cfg_baudrate,
            timeout=config.cfg_timeout_s,
        )
        data_ser = serial.Serial(
            config.data_port,
            baudrate=config.data_baudrate,
            timeout=config.data_timeout_s,
        )

        _send_profile(cfg_ser, active_profile, config)
        data_ser.reset_input_buffer()
        one_way_us = _measure_one_way_delay_us(
            cfg_ser,
            samples=config.rtt_samples,
            sample_delay_s=config.rtt_sample_delay_s,
            cli_prompt=config.cli_prompt,
        )
        _emit_status(f"[SYNC] Estimated one-way UART delay: {one_way_us} us", on_status)

        reader = _PacketReader(
            data_ser,
            magic_word=config.magic_word,
            max_packet_size=config.max_packet_size,
        )
        reader.start()

        if isinstance(start_us, datetime):
            resolved_start_us = datetime_to_us(start_us)
        elif start_us is None:
            resolved_start_us = now_us() + config.default_start_lead_us
        else:
            resolved_start_us = int(start_us)

        start_str = datetime.fromtimestamp(resolved_start_us / 1_000_000).strftime(
            "%H:%M:%S.%f"
        )
        fire_us = round(
            resolved_start_us - one_way_us - config.startup_delay_estimate_us
        )
        if fire_us < now_us():
            raise RadarError(f"start_us ({start_str}) is already in the past!")

        _emit_status(
            f"[SYNC] Waiting to start '{config.name}' at {start_str} "
            f"(fire_us={fire_us}) for {duration_s}s...",
            on_status,
        )

        spin_threshold_us = fire_us - _SPIN_WAIT_MARGIN_US
        while now_us() < spin_threshold_us:
            time.sleep(_POLL_INTERVAL_S)
        while now_us() < fire_us:
            pass

        cfg_ser.reset_input_buffer()
        cfg_ser.write(b"sensorStart\n")
        sensor_started = True

        sync_start_cycles = _read_sync_start_cycles(
            cfg_ser, timeout_s=config.sync_timeout_s
        )
        startup_delay_us = sync_start_cycles / (config.mss_clock_hz / 1_000_000.0)
        _emit_status(
            f"[SYNC] Started recording (SYNC_START_CYCLES={sync_start_cycles} -> "
            f"{startup_delay_us:.1f} us init delay)",
            on_status,
        )

        if startup_delay_us < config.startup_delay_estimate_us:
            diff_us = config.startup_delay_estimate_us - startup_delay_us
            _emit_status(
                f"[WARN] Frame 1 started {diff_us:.1f} us earlier than target "
                f"(startup delay {startup_delay_us:.1f} us < "
                f"estimate {config.startup_delay_estimate_us:.1f} us).",
                on_status,
                level=logging.WARNING,
            )
        elif startup_delay_us > config.startup_delay_estimate_us:
            diff_us = startup_delay_us - config.startup_delay_estimate_us
            _emit_status(
                f"[WARN] Frame 1 started {diff_us:.1f} us later than target "
                f"(startup delay {startup_delay_us:.1f} us > "
                f"estimate {config.startup_delay_estimate_us:.1f} us).",
                on_status,
                level=logging.WARNING,
            )

        sync_points: list[dict[str, Any]] = []
        sync_seq = 1
        sync_supported = True

        best_sync, sync_seq = _sample_dsp_sync_burst(
            cfg_ser,
            sync_seq,
            samples=config.sync_burst_samples,
            timeout_s=config.sync_timeout_s,
            cli_prompt=config.cli_prompt,
        )
        if best_sync is None:
            sync_supported = False
            _emit_status(
                "[WARN] Firmware does not support 'sync' CLI command; "
                "falling back to SYNC_START_CYCLES.",
                on_status,
                level=logging.WARNING,
            )
        else:
            sync_points.append(best_sync)

        end_us = resolved_start_us + round(duration_s * 1_000_000)
        sync_interval_us = (
            round(config.sync_interval_s * 1_000_000)
            if config.sync_interval_s > 0
            else 0
        )
        next_sync_us = now_us() + sync_interval_us
        while now_us() < end_us:
            cur_us = now_us()
            if (
                sync_supported
                and sync_interval_us > 0
                and cur_us >= next_sync_us
                and (end_us - cur_us) > _SYNC_END_GUARD_US
            ):
                best_sync, sync_seq = _sample_dsp_sync_burst(
                    cfg_ser,
                    sync_seq,
                    samples=config.sync_burst_samples,
                    timeout_s=config.sync_timeout_s,
                    cli_prompt=config.cli_prompt,
                )
                if best_sync is None:
                    sync_supported = False
                else:
                    sync_points.append(best_sync)
                next_sync_us = now_us() + sync_interval_us
            time.sleep(_POLL_INTERVAL_S)

        cfg_ser.write(b"sensorStop\n")
        cfg_ser.read_until(config.cli_prompt)
        sensor_started = False
        if _STOP_SETTLE_S > 0:
            time.sleep(_STOP_SETTLE_S)
        reader.stop(timeout_s=_READER_JOIN_TIMEOUT_S)

        if sync_supported:
            best_sync, sync_seq = _sample_dsp_sync_burst(
                cfg_ser,
                sync_seq,
                samples=config.sync_burst_samples,
                timeout_s=config.sync_timeout_s,
                cli_prompt=config.cli_prompt,
            )
            if best_sync is not None:
                sync_points.append(best_sync)
        captured_packets = list(reader.packets)
    finally:
        if sensor_started and cfg_ser is not None:
            try:
                cfg_ser.write(b"sensorStop\n")
            except Exception:  # pragma: no cover - best-effort hardware stop
                logger.debug(
                    "Failed to send best-effort sensorStop during cleanup.",
                    exc_info=True,
                )
        if reader is not None and reader.is_alive():
            reader.stop(timeout_s=_READER_JOIN_TIMEOUT_S)
        if cfg_ser is not None:
            cfg_ser.close()
        if data_ser is not None:
            data_ser.close()

    pkt_times_us = np.array([ts for ts, _ in captured_packets], dtype=np.float64)
    parsed = [
        _parse_packet(pkt, tlv_detected_points=config.tlv_detected_points)
        for _, pkt in captured_packets
    ]
    if not parsed:
        raise RadarError("No frames captured! Check COM ports and 5V/3A power supply.")

    estimated_dss_clock_hz: float | None
    if sync_points:
        cycles = np.array([p[1] for p in parsed], dtype=np.uint64)
        unwrapped = _unwrap_cycle_counts(
            cycles, approx_times_us=pkt_times_us, nominal_hz=config.dss_clock_hz
        )
        timestamps_us, fitted_dss_hz, sync_method = _reestimate_timestamps_from_sync(
            unwrapped,
            pkt_times_us,
            sync_points,
            nominal_hz=config.dss_clock_hz,
        )
        first_frame_start_us = float(timestamps_us[0])
        estimated_dss_clock_hz = fitted_dss_hz
        _emit_status(
            f"[SYNC] Aligned {len(timestamps_us)} frames via {sync_method} "
            f"({len(sync_points)} anchors, est_dss_hz={fitted_dss_hz:.3f})",
            on_status,
        )
    else:
        timestamps_us, first_frame_start_us = _compute_frame_timestamps_us(
            parsed=parsed,
            fire_us=fire_us,
            one_way_us=one_way_us,
            startup_delay_us=startup_delay_us,
            frame_period_ms=active_profile.frame_period_ms,
            dss_clock_hz=config.dss_clock_hz,
        )
        sync_method = "sync_start_cycles"
        estimated_dss_clock_hz = None

    frame_numbers = np.array([p[0] for p in parsed], dtype=np.uint32)
    points_per_frame = [p[2] for p in parsed]

    if config.trim_to_window:
        mask = (timestamps_us >= resolved_start_us) & (timestamps_us <= end_us)
        if not np.any(mask):
            raise RadarError(
                "No frames remain after trimming to [start_us, end_us]. "
                "Consider increasing lead time or disabling trim_to_window."
            )
        timestamps_us = timestamps_us[mask]
        frame_numbers = frame_numbers[mask]
        points_per_frame = [
            pts for pts, keep in zip(points_per_frame, mask, strict=True) if keep
        ]

    dropped = _compute_dropped_frames(frame_numbers)
    if dropped > 0:
        _emit_status(
            f"[WARN] Dropped {dropped} frames!", on_status, level=logging.WARNING
        )

    result = _save_recording_npz(
        output_path=output_path,
        timestamps_us=timestamps_us,
        frame_numbers=frame_numbers,
        points_per_frame=points_per_frame,
        label=clean_label,
        compressed=use_compression,
    )
    assert result.output_path is not None
    metadata = RecordingMetadata(
        name=config.name,
        cfg_port=config.cfg_port,
        data_port=config.data_port,
        cfg_baudrate=config.cfg_baudrate,
        data_baudrate=config.data_baudrate,
        profile_path=str(active_profile.source_path)
        if active_profile.source_path
        else None,
        label=clean_label,
        chirp_meta=active_profile.to_metadata_dict(),
        start_us=resolved_start_us,
        end_us=end_us,
        first_frame_start_us=round(first_frame_start_us),
        duration_s=duration_s,
        one_way_uart_delay_us=one_way_us,
        sync_start_cycles=sync_start_cycles,
        startup_delay_us=round(startup_delay_us, 3),
        startup_delay_estimate_us=config.startup_delay_estimate_us,
        mss_clock_hz=config.mss_clock_hz,
        dss_clock_hz=config.dss_clock_hz,
        total_frames=result.num_frames,
        dropped_frames=dropped,
        trimmed_to_window=config.trim_to_window,
        sync_method=sync_method,
        sync_anchors=len(sync_points),
        estimated_dss_clock_hz=estimated_dss_clock_hz,
    )
    resolved_meta_path = _resolve_metadata_path(result.output_path, metadata_path)
    _save_metadata_json(metadata, resolved_meta_path)
    _emit_status(
        f"[SAVE] Wrote {result.num_frames} frames to {result.output_path} "
        f"and {metadata.metadata_path} (dropped: {result.dropped_frames})",
        on_status,
    )
    return result, metadata


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build and return the command-line argument parser for standalone recording."""
    parser = argparse.ArgumentParser(
        description="Record TI IWR1843BOOST 4D point clouds to an .npz archive"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("radar_config.toml"),
        help="TOML configuration file",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="Optional radar .cfg profile overriding the TOML config",
    )
    parser.add_argument(
        "--cfg-port", type=str, default=None, help="CLI serial port override"
    )
    parser.add_argument(
        "--data-port", type=str, default=None, help="Data serial port override"
    )
    parser.add_argument(
        "--cfg-baudrate", type=int, default=None, help="CLI baud rate override"
    )
    parser.add_argument(
        "--data-baudrate", type=int, default=None, help="Data baud rate override"
    )
    parser.add_argument(
        "--name", type=str, default=None, help="Radar unit name override"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset/run_01/radar.npz"),
        help="Output .npz file path (or existing directory)",
    )
    parser.add_argument(
        "--metadata-output",
        type=Path,
        default=None,
        help="Optional output .json metadata file path (defaults next to --output)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Recording duration in seconds",
    )
    parser.add_argument(
        "--start-us",
        type=int,
        default=None,
        help="Optional Unix epoch start timestamp in microseconds",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="",
        help="Activity label stored inside the .npz archive",
    )
    parser.add_argument(
        "--sync-interval",
        type=float,
        default=None,
        help="Seconds between periodic `sync` CLI queries (0 disables periodic)",
    )
    parser.add_argument(
        "--sync-burst-samples",
        type=int,
        default=None,
        help="Number of consecutive `sync` CLI queries per burst",
    )
    parser.add_argument(
        "--compressed",
        action="store_true",
        help="Save the output archive using zlib compression",
    )
    parser.add_argument(
        "--trim-to-window",
        action="store_true",
        help="Discard frames timestamped outside [start_us, end_us]",
    )
    return parser


def _main(
    argv: Sequence[str] | None = None,
) -> tuple[RecordingResult, RecordingMetadata]:
    """Run the radar recorder CLI and return ``(result, metadata)``.

    Args:
        argv: Optional list of CLI argument strings (defaults to ``sys.argv[1:]``).

    Returns:
        Tuple of :class:`RecordingResult` and :class:`RecordingMetadata`.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.config.exists():
        radar_config = load_radar_config_from_toml(
            args.config, load_profile=args.profile is None
        )
    else:
        radar_config = create_radar_config()

    if args.cfg_port is not None:
        radar_config.cfg_port = args.cfg_port
    if args.data_port is not None:
        radar_config.data_port = args.data_port
    if args.cfg_baudrate is not None:
        radar_config.cfg_baudrate = args.cfg_baudrate
    if args.data_baudrate is not None:
        radar_config.data_baudrate = args.data_baudrate
    if args.name is not None:
        radar_config.name = args.name
    if args.sync_interval is not None:
        radar_config.sync_interval_s = args.sync_interval
    if args.sync_burst_samples is not None:
        radar_config.sync_burst_samples = args.sync_burst_samples
    if args.trim_to_window:
        radar_config.trim_to_window = True
    if args.compressed:
        radar_config.compressed = True
    if args.profile is not None:
        load_radar_profile(args.profile, config=radar_config)

    try:
        return record(
            config=radar_config,
            output_path=args.output,
            duration_s=args.duration,
            start_us=args.start_us,
            label=args.label,
            compressed=radar_config.compressed,
            metadata_path=args.metadata_output,
        )
    except KeyboardInterrupt:
        logger.info("Recording interrupted. No data was stored. Radar sensor stopped.")
        raise SystemExit(130) from None


if __name__ == "__main__":
    _main()
