"""Host clock helpers, UART RTT calibration, and DSP `sync` timestamp alignment."""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import numpy as np
import serial

from .config import (
    _DEFAULT_CLI_PROMPT,
    _DSS_CLOCK_HZ,
    _SYNC_DRIFT_TOLERANCE,
    RadarError,
)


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
    """Map unwrapped DSP frame cycles to Unix epoch microseconds via ``sync`` anchors.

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
