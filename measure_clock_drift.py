"""Measure IWR1843 DSP clock drift against host monotonic time."""

import argparse
import csv
import json
from pathlib import Path
import struct
import threading
import time
from typing import NamedTuple

import numpy as np
import serial

from record_radar import (
    DSS_CLOCK_HZ,
    HEADER_FMT,
    HEADER_SIZE,
    MAGIC_WORD,
    MSS_CLOCK_HZ,
    load_config,
    measure_one_way_delay_us,
    now_us,
    read_sync_start_cycles,
    send_cfg,
)

COUNTER_MODULUS = 1 << 32
MAX_PACKET_SIZE = 65_536
FRAME_TIMEOUT_S = 5.0


class FrameSample(NamedTuple):
    host_monotonic_ns: int
    arrival_time_us: int
    frame_number: int
    dsp_cycles: int


class FrameReader(threading.Thread):
    """Read frame timing fields without decoding or retaining point-cloud payloads."""

    def __init__(self, data_ser: serial.Serial):
        super().__init__(daemon=True)
        self.data_ser = data_ser
        self.stop_event = threading.Event()
        self.first_frame_event = threading.Event()
        self.done_event = threading.Event()
        self.frames: list[FrameSample] = []
        self.last_data_monotonic_ns = 0
        self.error: Exception | None = None

    def run(self):
        buf = bytearray()
        try:
            while not self.stop_event.is_set():
                chunk = self.data_ser.read(self.data_ser.in_waiting or 1)
                if not chunk:
                    continue
                self.last_data_monotonic_ns = time.monotonic_ns()
                buf.extend(chunk)

                while True:
                    marker = buf.find(MAGIC_WORD)
                    if marker < 0:
                        if len(buf) > len(MAGIC_WORD) - 1:
                            del buf[: -(len(MAGIC_WORD) - 1)]
                        break
                    if marker:
                        del buf[:marker]
                    if len(buf) < HEADER_SIZE:
                        break

                    packet_len = struct.unpack_from("<I", buf, 12)[0]
                    if packet_len < HEADER_SIZE or packet_len > MAX_PACKET_SIZE:
                        del buf[: len(MAGIC_WORD)]
                        continue
                    if len(buf) < packet_len:
                        break

                    header = struct.unpack_from(HEADER_FMT, buf, 0)
                    frame_num = header[4]
                    dsp_cycles = header[5]
                    self.frames.append(
                        FrameSample(
                            time.monotonic_ns(),
                            now_us(),
                            frame_num,
                            dsp_cycles,
                        )
                    )
                    self.first_frame_event.set()
                    del buf[:packet_len]
        except Exception as exc:
            self.error = exc
        finally:
            self.done_event.set()


def unwrap_counter(cycles: list[int]) -> list[int]:
    if not cycles:
        return []
    unwrapped = [cycles[0]]
    offset = 0
    for previous, current in zip(cycles, cycles[1:]):
        if current < previous:
            offset += COUNTER_MODULUS
        unwrapped.append(current + offset)
    return unwrapped


def estimate_frame_timestamps_us(
    frames: list[FrameSample], first_frame_start_us: int
) -> list[int]:
    unwrapped = unwrap_counter([frame.dsp_cycles for frame in frames])
    first_cycles = unwrapped[0]
    return [
        round(
            first_frame_start_us
            + (cycles - first_cycles) * 1_000_000.0 / DSS_CLOCK_HZ
        )
        for cycles in unwrapped
    ]


def analyze_frames(frames: list[FrameSample]) -> dict:
    if len(frames) < 3:
        raise RuntimeError(f"Need at least 3 frames to estimate drift; captured {len(frames)}.")

    mono_ns = np.asarray([frame.host_monotonic_ns for frame in frames], dtype=np.int64)
    cycles = [frame.dsp_cycles for frame in frames]
    host_elapsed_s = (mono_ns - mono_ns[0]).astype(np.float64) / 1_000_000_000.0
    unwrapped = np.asarray(unwrap_counter(cycles), dtype=np.float64)
    radar_elapsed_s = (unwrapped - unwrapped[0]) / DSS_CLOCK_HZ

    duration_s = float(host_elapsed_s[-1])
    bin_seconds = min(10.0, duration_s / 3.0)
    bin_ids = np.floor(host_elapsed_s / bin_seconds).astype(np.int64)
    unique_bins = np.unique(bin_ids)
    binned_host = np.array(
        [np.median(host_elapsed_s[bin_ids == bin_id]) for bin_id in unique_bins]
    )
    binned_radar = np.array(
        [np.median(radar_elapsed_s[bin_ids == bin_id]) for bin_id in unique_bins]
    )
    if binned_host.size < 3:
        raise RuntimeError("Capture was too short to fit clock drift across time bins.")

    slope, intercept = np.polyfit(binned_host, binned_radar, 1)
    residuals_us = (binned_radar - (intercept + slope * binned_host)) * 1_000_000.0
    drift_ppm = (float(slope) - 1.0) * 1_000_000.0

    return {
        "frames_received": len(frames),
        "duration_s": duration_s,
        "nominal_dsp_clock_hz": DSS_CLOCK_HZ,
        "estimated_dsp_clock_hz": float(DSS_CLOCK_HZ * slope),
        "estimated_drift_ppm": drift_ppm,
        "estimated_drift_us_per_hour": drift_ppm * 3_600.0,
        "fitted_drift_over_capture_us": drift_ppm * duration_s,
        "first_to_last_elapsed_difference_us": float(
            (radar_elapsed_s[-1] - host_elapsed_s[-1]) * 1_000_000.0
        ),
        "fit_residual_p95_abs_us": float(np.percentile(np.abs(residuals_us), 95)),
        "interpretation": (
            "Positive drift means the radar clock runs faster than host monotonic time. "
            "The fitted rate estimates clock drift; first-to-last difference also includes "
            "changes in UART, driver, and packet buffering latency. Absolute frame-to-UTC "
            "offset cannot be measured without an independent hardware time reference."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Measure IWR1843 frame-clock drift.")
    parser.add_argument("--config", type=Path, default=Path("radar_config.toml"))
    parser.add_argument(
        "--duration",
        type=float,
        default=3_600.0,
        help="Capture duration in seconds (default: 3600).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("clock_drift.json"),
        help="Summary JSON path; a sibling CSV contains per-frame timing data.",
    )
    parser.add_argument(
        "--skip-config",
        action="store_true",
        help="Use the radar's current configuration without sending profile_cfg.",
    )
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("--duration must be greater than zero")

    print("loading config")
    cfg = load_config(args.config)
    cfg_ser = serial.Serial(cfg["cfg_port"], baudrate=cfg["cfg_baudrate"], timeout=1.0)
    data_ser = serial.Serial(cfg["data_port"], baudrate=cfg["data_baudrate"], timeout=0.05)
    reader = None
    chirp_meta = None
    one_way_us = None
    scheduled_start_us = None
    sync_start_cycles = None
    try:
        chirp_meta = send_cfg(
            cfg_ser, cfg["profile_cfg"], send_config=not args.skip_config
        )
        one_way_us = measure_one_way_delay_us(cfg_ser, samples=cfg["rtt_samples"])
        print(f"Estimated one-way CFG UART delay: {one_way_us} us")
        data_ser.reset_input_buffer()
        reader = FrameReader(data_ser)
        reader.start()

        scheduled_start_us = now_us() + 200_000
        fire_us = scheduled_start_us - one_way_us
        if fire_us < now_us():
            raise RuntimeError("Scheduled start is too soon; retry the capture.")
        while now_us() < fire_us - 1_000:
            time.sleep(0.001)
        while now_us() < fire_us:
            pass

        cfg_ser.reset_input_buffer()
        start_command = b"sensorStart 0\n" if args.skip_config else b"sensorStart\n"
        cfg_ser.write(start_command)
        sync_start_cycles = read_sync_start_cycles(cfg_ser, timeout_s=1.0)
        startup_delay_us = sync_start_cycles / (MSS_CLOCK_HZ / 1_000_000.0)
        print(
            f"Firmware startup delay: {startup_delay_us:.1f} us "
            f"({sync_start_cycles} MSS cycles)"
        )
        print(f"Waiting for first frame; then capturing for {args.duration:g} seconds.")
        if not reader.first_frame_event.wait(timeout=10.0):
            if reader.error:
                raise RuntimeError("Frame reader failed.") from reader.error
            raise TimeoutError("No radar frame received within 10 seconds of sensorStart.")

        capture_start = reader.frames[0].host_monotonic_ns
        next_report = 60.0
        while True:
            if reader.done_event.is_set():
                if reader.error:
                    raise RuntimeError("Frame reader stopped unexpectedly.") from reader.error
                raise RuntimeError("Frame reader stopped before capture completed.")
            elapsed_s = (time.monotonic_ns() - capture_start) / 1_000_000_000.0
            last_frame_ns = reader.frames[-1].host_monotonic_ns
            if time.monotonic_ns() - last_frame_ns > FRAME_TIMEOUT_S * 1_000_000_000:
                if reader.last_data_monotonic_ns <= last_frame_ns:
                    reason = "No new data received on the radar data serial port"
                else:
                    reason = "Serial data is arriving, but no complete radar frames are being parsed"
                raise TimeoutError(
                    f"{reason} for {FRAME_TIMEOUT_S:g} seconds; "
                    "stopping capture. Check the radar, serial connection, and packet stream."
                )
            if elapsed_s >= args.duration:
                break
            if elapsed_s >= next_report:
                print(f"Captured {len(reader.frames)} frames; {elapsed_s / 60.0:.0f} minutes elapsed.")
                next_report += 60.0
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("Capture interrupted; analyzing frames collected so far.")
    finally:
        try:
            cfg_ser.write(b"sensorStop\n")
        except (serial.SerialException, OSError):
            pass
        if reader is not None:
            reader.stop_event.set()
            reader.join(timeout=2.0)
        cfg_ser.close()
        data_ser.close()

    if reader is None or reader.error:
        if reader is not None and reader.error:
            raise RuntimeError("Frame reader failed.") from reader.error
        raise RuntimeError("No frame reader was started.")
    if not reader.frames:
        raise RuntimeError("No frames captured; cannot estimate frame timestamps.")
    if (
        chirp_meta is None
        or one_way_us is None
        or scheduled_start_us is None
        or sync_start_cycles is None
    ):
        raise RuntimeError("Capture ended before timestamp synchronization completed.")

    startup_delay_us = sync_start_cycles / (MSS_CLOCK_HZ / 1_000_000.0)
    frame_period_us = chirp_meta["frame_period_ms"] * 1_000.0
    first_frame_start_us = (
        scheduled_start_us
        + startup_delay_us
        + (reader.frames[0].frame_number - 1) * frame_period_us
    )
    estimated_timestamps_us = estimate_frame_timestamps_us(
        reader.frames, int(round(first_frame_start_us))
    )
    summary = analyze_frames(reader.frames)
    summary.update(
        {
            "scheduled_start_us": scheduled_start_us,
            "one_way_uart_delay_us": one_way_us,
            "sync_start_cycles": sync_start_cycles,
            "startup_delay_us": startup_delay_us,
            "frame_period_us": frame_period_us,
            "first_frame_start_us": int(round(first_frame_start_us)),
            "mss_clock_hz": MSS_CLOCK_HZ,
            "dss_clock_hz_used_for_timestamps": DSS_CLOCK_HZ,
        }
    )
    csv_path = args.out.with_suffix(".csv")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as json_file:
        json.dump(summary, json_file, indent=2)
        json_file.write("\n")
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            (
                "arrival_time_us",
                "frame_number",
                "dsp_cycles",
                "estimated_timestamp_us",
            )
        )
        writer.writerows(
            (
                frame.arrival_time_us,
                frame.frame_number,
                frame.dsp_cycles,
                estimated_timestamp_us,
            )
            for frame, estimated_timestamp_us in zip(
                reader.frames, estimated_timestamps_us
            )
        )

    print(f"Estimated clock drift: {summary['estimated_drift_ppm']:.3f} ppm")
    print(f"Equivalent drift: {summary['estimated_drift_us_per_hour']:.1f} us/hour")
    print(
        "First-to-last observed difference: "
        f"{summary['first_to_last_elapsed_difference_us']:.1f} us"
    )
    print(f"Wrote {args.out} and {csv_path}")
    print(summary["interpretation"])


if __name__ == "__main__":
    main()
