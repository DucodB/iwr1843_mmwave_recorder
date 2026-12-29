"""High-level radar recording orchestration."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import serial

from .config import (
    _POLL_INTERVAL_S,
    _READER_JOIN_TIMEOUT_S,
    _SPIN_WAIT_MARGIN_US,
    _STOP_SETTLE_S,
    _SYNC_END_GUARD_US,
    RadarConfig,
    RadarError,
    RadarProfile,
)
from .protocol import _PacketReader, _parse_packet, _send_profile
from .storage import (
    RecordingMetadata,
    RecordingResult,
    _resolve_metadata_path,
    _save_metadata_json,
    _save_recording_npz,
)
from .sync import (
    _compute_frame_timestamps_us,
    _measure_one_way_delay_us,
    _read_sync_start_cycles,
    _reestimate_timestamps_from_sync,
    _sample_dsp_sync_burst,
    _unwrap_cycle_counts,
    datetime_to_us,
    now_us,
)

logger = logging.getLogger("record_radar")


def _emit_status(
    message: str,
    on_status: Callable[[str], None] | None = None,
    level: int = logging.INFO,
) -> None:
    """Log a status message and optionally forward it to ``on_status``.

    Args:
        message: Human-readable status or warning string.
        on_status: Optional callback invoked with ``message``.
        level: Standard ``logging`` severity level.
    """
    logger.log(level, "%s", message)
    if on_status is not None:
        on_status(message)


def _wait_until_us(target_us: int) -> None:
    """Sleep until close to ``target_us``, then busy-wait for trigger precision.

    Args:
        target_us: Target Unix epoch timestamp in integer microseconds.
    """
    spin_threshold_us = target_us - _SPIN_WAIT_MARGIN_US
    while now_us() < spin_threshold_us:
        time.sleep(_POLL_INTERVAL_S)
    while now_us() < target_us:
        pass


def _log_startup_offset(
    startup_delay_us: float,
    estimate_us: float,
    on_status: Callable[[str], None] | None = None,
) -> None:
    """Warn if measured startup delay differs from the configured estimate.

    Args:
        startup_delay_us: Firmware-reported startup delay in microseconds.
        estimate_us: Configured expected startup delay in microseconds.
        on_status: Optional callback receiving formatted warning messages.
    """
    if startup_delay_us < estimate_us:
        diff_us = estimate_us - startup_delay_us
        _emit_status(
            f"[WARN] Frame 1 started {diff_us:.1f} us earlier than target "
            f"(startup delay {startup_delay_us:.1f} us < estimate {estimate_us:.1f} us).",
            on_status,
            level=logging.WARNING,
        )
    elif startup_delay_us > estimate_us:
        diff_us = startup_delay_us - estimate_us
        _emit_status(
            f"[WARN] Frame 1 started {diff_us:.1f} us later than target "
            f"(startup delay {startup_delay_us:.1f} us > estimate {estimate_us:.1f} us).",
            on_status,
            level=logging.WARNING,
        )


def _align_frame_timestamps(
    captured_packets: list[tuple[int, bytes]],
    parsed: list[tuple[int, int, np.ndarray]],
    sync_points: list[dict[str, Any]],
    config: RadarConfig,
    active_profile: RadarProfile,
    fire_us: int,
    one_way_us: int,
    startup_delay_us: float,
    on_status: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, float, str, float | None]:
    """Compute final per-frame Unix epoch timestamps using ``sync`` or fallback.

    Args:
        captured_packets: Raw ``(arrival_us, packet_bytes)`` captures.
        parsed: Parsed ``(frame_number, cpu_cycles, points)`` entries.
        sync_points: Collected firmware ``sync`` anchor samples.
        config: Active radar configuration.
        active_profile: Active radar chirp profile.
        fire_us: Host Unix epoch microseconds when ``sensorStart`` was sent.
        one_way_us: Estimated one-way UART delay in microseconds.
        startup_delay_us: Firmware-reported startup delay in microseconds.
        on_status: Optional callback receiving alignment status messages.

    Returns:
        Tuple ``(timestamps_us, first_frame_start_us, sync_method, est_dss_hz)``.
    """
    if sync_points:
        pkt_times_us = np.array([ts for ts, _ in captured_packets], dtype=np.float64)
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
        _emit_status(
            f"[SYNC] Aligned {len(timestamps_us)} frames via {sync_method} "
            f"({len(sync_points)} anchors, est_dss_hz={fitted_dss_hz:.3f})",
            on_status,
        )
        return timestamps_us, float(timestamps_us[0]), sync_method, fitted_dss_hz

    timestamps_us, first_frame_start_us = _compute_frame_timestamps_us(
        parsed=parsed,
        fire_us=fire_us,
        one_way_us=one_way_us,
        startup_delay_us=startup_delay_us,
        frame_period_ms=active_profile.frame_period_ms,
        dss_clock_hz=config.dss_clock_hz,
    )
    return timestamps_us, first_frame_start_us, "sync_start_cycles", None


def _compute_dropped_frames(frame_numbers: np.ndarray) -> int:
    """Compute missing frame count from positive gaps in sequence numbers.

    Args:
        frame_numbers: 1-D array of firmware frame sequence numbers.

    Returns:
        Total number of missing frames inferred from gaps greater than 1.
    """
    if len(frame_numbers) <= 1:
        return 0
    diffs = np.diff(frame_numbers.astype(np.int64))
    return int(np.sum(np.maximum(diffs - 1, 0)))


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
    lead_s: float = 0.0,
    trim_to_window: bool | None = None,
) -> tuple[RecordingResult, RecordingMetadata]:
    """Record synchronized radar frames for ``duration_s`` starting at ``start_us``.

    Opens both UART ports, pushes the ``.cfg`` profile, calibrates one-way UART
    delay, waits until ``start_us - lead_s`` to trigger capture, collects TLV
    point cloud packets until ``start_us + duration_s`` (sampling periodic
    firmware ``sync`` anchors if supported), computes microsecond timestamps,
    optionally trims frames to ``[start_us, start_us + duration_s]``, and saves
    arrays to ``.npz`` with metadata in a separate ``.json`` file.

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
        lead_s: Optional seconds to start the sensor early before ``start_us``
            (must be non-negative). Capture still ends at
            ``start_us + duration_s``.
        trim_to_window: Optional override for ``config.trim_to_window``. When
            enabled, frames outside ``[start_us, start_us + duration_s]`` are
            discarded before saving.

    Returns:
        Tuple ``(result, metadata)`` containing the saved
        :class:`RecordingResult` and :class:`RecordingMetadata`.

    Raises:
        ValueError: If ``duration_s <= 0``, ``lead_s < 0``, or no radar profile
            is available.
        RadarError: If ``start_us - lead_s`` is in the past, RTT calibration
            fails, the radar reports a config error, or no frames are captured.
        TimeoutError: If ``SYNC_START_CYCLES`` is not received before timeout.
    """
    if duration_s <= 0:
        raise ValueError(f"duration_s must be positive, got {duration_s}.")
    if lead_s < 0:
        raise ValueError(f"lead_s must be non-negative, got {lead_s}.")

    active_profile = profile if profile is not None else config.profile
    if active_profile is None:
        raise ValueError(
            "No RadarProfile configured. Call load_radar_profile(..., config=config) "
            "or pass profile= to create_radar_config()/record()."
        )

    use_compression = config.compressed if compressed is None else compressed
    use_trim = config.trim_to_window if trim_to_window is None else trim_to_window
    lead_us = round(lead_s * 1_000_000)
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
            resolved_start_us = now_us() + config.default_start_lead_us + lead_us
        else:
            resolved_start_us = int(start_us)

        capture_start_us = resolved_start_us - lead_us
        start_str = datetime.fromtimestamp(resolved_start_us / 1_000_000).strftime(
            "%H:%M:%S.%f"
        )
        capture_start_str = datetime.fromtimestamp(
            capture_start_us / 1_000_000
        ).strftime("%H:%M:%S.%f")
        fire_us = round(
            capture_start_us - one_way_us - config.startup_delay_estimate_us
        )
        if fire_us < now_us():
            if lead_us > 0:
                raise RadarError(
                    f"start_us ({start_str}) minus lead_s ({lead_s}s) is already "
                    "in the past!"
                )
            raise RadarError(f"start_us ({start_str}) is already in the past!")

        if lead_us > 0:
            _emit_status(
                f"[SYNC] Waiting to start '{config.name}' at {capture_start_str} "
                f"(target={start_str}, lead={lead_s}s, fire_us={fire_us}) "
                f"for {duration_s}s...",
                on_status,
            )
        else:
            _emit_status(
                f"[SYNC] Waiting to start '{config.name}' at {start_str} "
                f"(fire_us={fire_us}) for {duration_s}s...",
                on_status,
            )
        _wait_until_us(fire_us)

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
        _log_startup_offset(
            startup_delay_us, config.startup_delay_estimate_us, on_status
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

    parsed = [
        _parse_packet(pkt, tlv_detected_points=config.tlv_detected_points)
        for _, pkt in captured_packets
    ]
    if not parsed:
        raise RadarError("No frames captured! Check COM ports and 5V/3A power supply.")

    timestamps_us, first_frame_start_us, sync_method, estimated_dss_clock_hz = (
        _align_frame_timestamps(
            captured_packets=captured_packets,
            parsed=parsed,
            sync_points=sync_points,
            config=config,
            active_profile=active_profile,
            fire_us=fire_us,
            one_way_us=one_way_us,
            startup_delay_us=startup_delay_us,
            on_status=on_status,
        )
    )

    frame_numbers = np.array([p[0] for p in parsed], dtype=np.uint32)
    points_per_frame = [p[2] for p in parsed]

    if use_trim:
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
        first_frame_start_us = float(timestamps_us[0])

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
        trimmed_to_window=use_trim,
        sync_method=sync_method,
        sync_anchors=len(sync_points),
        estimated_dss_clock_hz=estimated_dss_clock_hz,
    )
    resolved_meta_path = _resolve_metadata_path(result.output_path, metadata_path)
    _save_metadata_json(metadata, resolved_meta_path)
    _emit_status(
        f"[SAVE] Wrote {result.num_frames} frames to {result.output_path} "
        f"and {metadata.metadata_path} (dropped: {metadata.dropped_frames})",
        on_status,
    )
    return result, metadata
