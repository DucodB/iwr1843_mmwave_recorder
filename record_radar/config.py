"""Configuration dataclasses, constants, error type, and profile/TOML loaders."""

from __future__ import annotations

import struct
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_MAGIC_WORD: bytes = b"\x02\x01\x04\x03\x06\x05\x08\x07"
_HEADER_FMT: str = "<Q8I"
_HEADER_SIZE: int = struct.calcsize(_HEADER_FMT)  # 40 bytes
_TLV_HEADER_FMT: str = "<2I"
_TLV_HEADER_SIZE: int = struct.calcsize(_TLV_HEADER_FMT)  # 8 bytes
_TLV_DETECTED_POINTS: int = 1

_MSS_CLOCK_HZ: float = 200_000_000.0  # 200 MHz ARM Cortex-R4F PMU counter
_DSS_CLOCK_HZ: float = 599986818.2070328  # 600 MHz C674x DSP TSCL counter
_DEFAULT_CLI_PROMPT: bytes = b"mmwDemo:/>"

_STOP_SETTLE_S: float = 0.1
_READER_JOIN_TIMEOUT_S: float = 1.0
_SPIN_WAIT_MARGIN_US: int = 1_000
_POLL_INTERVAL_S: float = 0.001
_SYNC_END_GUARD_US: int = 50_000
_SYNC_DRIFT_TOLERANCE: float = 0.005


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
        """Return chirp and frame timing parameters as a JSON-serializable dict."""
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
    """Hardware, serial, timing, synchronization, and output settings for a radar.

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

    for int_key in (
        "cfg_baudrate",
        "data_baudrate",
        "rtt_samples",
        "sync_burst_samples",
        "default_start_lead_us",
        "tlv_detected_points",
        "max_packet_size",
    ):
        if int_key in kwargs:
            kwargs[int_key] = int(kwargs[int_key])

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
