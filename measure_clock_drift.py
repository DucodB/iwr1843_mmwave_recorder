"""Measure IWR1843 DSP clock drift against host monotonic time."""

import argparse
import csv
import json
from pathlib import Path
import struct
import threading
import time

import numpy as np
import serial

from record_radar import DSS_CLOCK_HZ, HEADER_FMT, HEADER_SIZE, MAGIC_WORD, load_config, send_cfg

COUNTER_MODULUS = 1 << 32
MAX_PACKET_SIZE = 65_536


class FrameReader(threading.Thread):
    def __init__(self, data_ser: serial.Serial):
        super().__init__(daemon=True)
        self.data_ser = data_ser
        self.stop_event = threading.Event()
        self.first_frame_event = threading.Event()
        self.done_event = threading.Event()
        self.frames: list[tuple[int, int, int, int]] = []
        self.error: Exception | None = None

    def run(self):
        buf = bytearray()
        try:
            while not self.stop_event.is_set():
                chunk = self.data_ser.read(self.data_ser.in_waiting or 1)
                if not chunk:
                    continue

                receive_mono_ns = time.monotonic_ns()
                receive_unix_ns = time.time_ns()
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
                        (receive_mono_ns, receive_unix_ns, frame_num, dsp_cycles)
                    )
                    self.first_frame_event.set()
                    del buf[:packet_len]
        except Exception as exc:
            self.error = exc
        finally:
            self.done_event.set()


def unwrap_counter(cycles: np.ndarray) -> np.ndarray:
    unwrapped = np.empty(cycles.size, dtype=np.uint64)
    offset = 0
    unwrapped[0] = cycles[0]
    for index in range(1, cycles.size):
        if cycles[index] < cycles[index - 1]:
            offset += COUNTER_MODULUS
        unwrapped[index] = int(cycles[index]) + offset
    return unwrapped


def analyze_frames(frames: list[tuple[int, int, int, int]], bin_seconds: float = 10.0) -> tuple[dict, list[dict]]:
    if len(frames) < 3:
        raise RuntimeError(f"Need at least 3 frames to estimate drift; captured {len(frames)}.")

    samples = np.asarray(frames, dtype=np.uint64)
    mono_ns = samples[:, 0]
    unix_ns = samples[:, 1]
    frame_numbers = samples[:, 2]
    cycles = samples[:, 3]
    unwrapped = unwrap_counter(cycles)

    host_elapsed_s = (mono_ns - mono_ns[0]).astype(np.float64) / 1_000_000_000.0
    radar_elapsed_s = (unwrapped - unwrapped[0]).astype(np.float64) / DSS_CLOCK_HZ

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
    duration_s = float(host_elapsed_s[-1])
    drift_ppm = (float(slope) - 1.0) * 1_000_000.0
    endpoint_difference_us = float(radar_elapsed_s[-1] - host_elapsed_s[-1]) * 1_000_000.0

    records = []
    for index in range(len(frames)):
        records.append(
            {
                "frame_number": int(frame_numbers[index]),
                "dsp_cycles": int(cycles[index]),
                "host_monotonic_ns": int(mono_ns[index]),
                "host_unix_ns": int(unix_ns[index]),
                "radar_elapsed_s": float(radar_elapsed_s[index]),
                "host_elapsed_s": float(host_elapsed_s[index]),
                "radar_minus_host_elapsed_us": float(
                    (radar_elapsed_s[index] - host_elapsed_s[index]) * 1_000_000.0
                ),
            }
        )

    summary = {
        "frames_received": int(len(frames)),
        "duration_s": duration_s,
        "nominal_dsp_clock_hz": DSS_CLOCK_HZ,
        "estimated_dsp_clock_hz": float(DSS_CLOCK_HZ * slope),
        "estimated_drift_ppm": drift_ppm,
        "estimated_drift_us_per_hour": drift_ppm * 3_600.0,
        "fitted_drift_over_capture_us": drift_ppm * duration_s,
        "first_to_last_elapsed_difference_us": endpoint_difference_us,
        "fit_residual_p95_abs_us": float(np.percentile(np.abs(residuals_us), 95)),
        "first_packet_receive_unix_ns": int(unix_ns[0]),
        "last_packet_receive_unix_ns": int(unix_ns[-1]),
        "interpretation": (
            "Positive drift means the radar clock runs faster than host monotonic time. "
            "The fitted rate estimates clock drift; first-to-last difference also includes "
            "changes in UART, driver, and packet buffering latency. Absolute frame-to-UTC "
            "offset cannot be measured without an independent hardware time reference."
        ),
    }
    return summary, records


def main():
    parser = argparse.ArgumentParser(description="Measure IWR1843 frame-clock drift.")
    parser.add_argument("--config", type=Path, default=Path("radar_config.toml"))
    parser.add_argument("--duration", type=float, default=3_600.0, help="Capture duration in seconds (default: 3600).")
    parser.add_argument("--out", type=Path, default=Path("clock_drift.json"), help="Summary JSON path; a sibling CSV is also written.")
    parser.add_argument("--skip-config", action="store_true", help="Use the radar's current configuration without sending profile_cfg.")
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("--duration must be greater than zero")

    cfg = load_config(args.config)
    cfg_ser = serial.Serial(cfg["cfg_port"], baudrate=cfg["cfg_baudrate"], timeout=1.0)
    data_ser = serial.Serial(cfg["data_port"], baudrate=cfg["data_baudrate"], timeout=0.05)
    reader = None
    try:
        send_cfg(cfg_ser, cfg["profile_cfg"], send_config=not args.skip_config)
        data_ser.reset_input_buffer()
        reader = FrameReader(data_ser)
        reader.start()

        cfg_ser.reset_input_buffer()
        start_command = b"sensorStart 0\n" if args.skip_config else b"sensorStart\n"
        cfg_ser.write(start_command)
        print(f"Waiting for first frame; then capturing for {args.duration:.0f} seconds.")
        if not reader.first_frame_event.wait(timeout=10.0):
            if reader.error:
                raise RuntimeError("Frame reader failed.") from reader.error
            raise TimeoutError("No radar frame received within 10 seconds of sensorStart.")

        capture_start = reader.frames[0][0]
        next_report = 60.0
        while True:
            if reader.done_event.is_set():
                if reader.error:
                    raise RuntimeError("Frame reader stopped unexpectedly.") from reader.error
                raise RuntimeError("Frame reader stopped before capture completed.")
            elapsed_s = (time.monotonic_ns() - capture_start) / 1_000_000_000.0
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

    summary, records = analyze_frames(reader.frames)
    csv_path = args.out.with_suffix(".csv")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as json_file:
        json.dump(summary, json_file, indent=2)
        json_file.write("\n")
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    print(f"Estimated clock drift: {summary['estimated_drift_ppm']:.3f} ppm")
    print(f"Equivalent drift: {summary['estimated_drift_us_per_hour']:.1f} us/hour")
    print(f"First-to-last observed difference: {summary['first_to_last_elapsed_difference_us']:.1f} us")
    print(f"Wrote {args.out} and {csv_path}")
    print(summary["interpretation"])


if __name__ == "__main__":
    main()