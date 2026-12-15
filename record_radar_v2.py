"""
Standalone TI IWR1843BOOST 4D point cloud recorder (x, y, z, doppler).
Loads settings from radar_config.toml, aligns with a PTP-disciplined system clock
via firmware `sync` CLI queries (600 MHz DSP TSCL counter) with fallback to UART RTT
calibration + SYNC_START_CYCLES (200 MHz MSS), and writes radar.parquet + metadata.json.
Can be run directly via CLI or imported (`load_config`, `record`, `now_us`) from another script.
"""

import argparse
import json
from pathlib import Path
import re
import struct
import threading
import time
from datetime import datetime

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

import numpy as np
import polars as pl
import serial

MAGIC_WORD = b"\x02\x01\x04\x03\x06\x05\x08\x07"
HEADER_FMT = "<Q8I"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 40 bytes
TLV_HEADER_FMT = "<2I"
TLV_HEADER_SIZE = struct.calcsize(TLV_HEADER_FMT)  # 8 bytes
TLV_DETECTED_POINTS = 1

MSS_CLOCK_HZ = 200_000_000.0  # 200 MHz ARM Cortex-R4F PMU counter (SYNC_START_CYCLES)
DSS_CLOCK_HZ = 599986818.2070328  # 600 MHz C674x DSP TSCL counter (stats->frameStartTimeStamp)


def now_us() -> int:
    """Return current system Unix epoch time in integer microseconds."""
    return time.time_ns() // 1_000


# load config from radar_config.toml, with defaults for missing values
def load_config(toml_path: Path = Path("radar_config.toml")) -> dict:
    with open(toml_path, "rb") as f:
        raw = tomllib.load(f)
    cfg = raw.get("radar", raw)
    return {
        "name": cfg.get("name", "iwr1843_front"),
        "cfg_port": cfg.get("cfg_port", "COM4"),
        "data_port": cfg.get("data_port", "COM5"),
        "cfg_baudrate": int(cfg.get("cfg_baudrate", 115200)),
        "data_baudrate": int(cfg.get("data_baudrate", 921600)),
        "profile_cfg": Path(cfg.get("profile_cfg", "indoor_4cm.cfg")),
        "rtt_samples": int(cfg.get("rtt_samples", 20)),
    }


# read the radar cfg file and extract values needed for metadata.
def parse_cfg_metadata(cfg_path: Path) -> dict:
    meta = {}
    for raw_line in cfg_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        parts = line.split()

        if line.startswith("channelCfg"):
            meta["num_rx"] = bin(int(parts[1])).count("1")
            meta["num_tx"] = bin(int(parts[2])).count("1")
        elif line.startswith("profileCfg"):
            meta["idle_time_us"] = float(parts[2])
            meta["ramp_end_time_us"] = float(parts[4])
            meta["chirp_duration_us"] = meta["idle_time_us"] + meta["ramp_end_time_us"]
            meta["num_adc_samples"] = int(parts[10])
        elif line.startswith("frameCfg"):
            meta["num_loops"] = int(parts[3])
            meta["frame_period_ms"] = float(parts[5])
            meta["fps"] = round(1000.0 / meta["frame_period_ms"], 2)
    meta["active_frame_us"] = round(
        meta["chirp_duration_us"] * meta["num_tx"] * meta["num_loops"], 3
    )
    return meta

#  Background thread that drains the UART data port and extracts complete TLV packets.
class PacketReader(threading.Thread):
    def __init__(self, ser: serial.Serial):
        super().__init__(daemon=True)
        self.ser = ser
        self.stop_event = threading.Event()
        self.packets: list[tuple[int, bytes]] = []

    def run(self):
        buf = bytearray()
        while not self.stop_event.is_set():
            chunk = self.ser.read(self.ser.in_waiting or 1)
            if not chunk:
                continue
            # Keep bytes across reads because a packet may arrive in multiple chunks.
            ts_us = now_us()
            buf.extend(chunk)

            while True:
                idx = buf.find(MAGIC_WORD)
                if idx == -1:
                    # Preserve a possible partial magic word at the end of the buffer.
                    if len(buf) > 7:
                        del buf[:-7]
                    break
                if idx > 0:
                    # Discard noise preceding the next packet boundary.
                    del buf[:idx]
                if len(buf) < HEADER_SIZE:
                    break

                # The packet length field is at byte offset 12 in the radar header.
                total_len = struct.unpack_from("<I", buf, 12)[0]
                if total_len < HEADER_SIZE or total_len > 65536:
                    # Skip past this candidate marker and search for a valid header.
                    del buf[:8]
                    continue
                if len(buf) < total_len:
                    break

                # Store complete packets; any following packet remains in the buffer.
                self.packets.append((ts_us, bytes(buf[:total_len])))
                del buf[:total_len]


def send_cfg(cfg_ser: serial.Serial, cfg_path: Path, send_config : bool) -> dict:
    """Send chirp configuration lines to the CLI port without issuing sensorStart."""
    chirp_meta = parse_cfg_metadata(cfg_path)
    if not send_config:
        return chirp_meta
    cfg_ser.write(b"sensorStop\n")
    time.sleep(0.1)
    cfg_ser.reset_input_buffer()

    for raw_line in cfg_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%") or line in ("sensorStop", "sensorStart"):
            continue
        # Send one command at a time so errors can be tied to the command that caused them.
        cfg_ser.write((line + "\n").encode("ascii"))
        resp = cfg_ser.read_until(b"mmwDemo:/>").decode("ascii", errors="ignore")
        if "Error" in resp:
            raise RuntimeError(f"Radar error on '{line}': {resp.strip()}")
    return chirp_meta

def measure_one_way_delay_us(cfg_ser: serial.Serial, samples: int = 20) -> int:
    # Clear the input and synchronize with the command prompt before timing responses.
    cfg_ser.reset_input_buffer()
    cfg_ser.write(b"\n")
    cfg_ser.read_until(b"mmwDemo:/>")

    rtts = []
    # Measure a round trip, then use half its median as the one-way estimate.
    for _ in range(samples):
        t0 = time.time_ns()
        cfg_ser.write(b"\n")
        resp = cfg_ser.read_until(b"mmwDemo:/>")
        t1 = time.time_ns()
        if b"mmwDemo:/>" in resp:
            rtts.append((t1 - t0) // 1_000)
        time.sleep(0.002)

    if not rtts:
        raise RuntimeError("Failed to measure UART RTT on CFG port.")
    return int(np.median(rtts)) // 2

# read cli output after 'sensorStart' until 'SYNC_START_CYCLES <uint>' is printed. Returns the cycle count elapsed between sensorStart and first frame trigger (200 MHz MSS R4F cycles).
def read_sync_start_cycles(cfg_ser: serial.Serial, timeout_s: float = 1.0) -> int:
    deadline = time.monotonic() + timeout_s
    buf = ""
    while time.monotonic() < deadline:
        chunk = cfg_ser.read(cfg_ser.in_waiting or 1).decode("ascii", errors="ignore")
        if chunk:
            buf += chunk
            match = re.search(r"SYNC_START_CYCLES\s+(\d+)", buf)
            if match:
                return int(match.group(1))
    raise TimeoutError(f"Timed out waiting for SYNC_START_CYCLES on CFG port. Buffer: {buf!r}")


def query_dsp_sync(cfg_ser: serial.Serial, seq: int, timeout_s: float = 1.0) -> dict | None:
    """
    Send `sync <seq>` over the CFG port and parse `SYNC <seq> <rx_cycles> <reply_cycles>`.
    Returns timing and cycle fields, or None if the firmware does not support `sync`.
    """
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
            # Drain trailing "Done\nmmwDemo:/>" so the CLI prompt is ready for the next command.
            if "mmwDemo:/>" not in line[match.end():]:
                cfg_ser.read_until(b"mmwDemo:/>")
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
            if "mmwDemo:/>" not in line:
                cfg_ser.read_until(b"mmwDemo:/>")
            return None
        if "Error" in line:
            if "mmwDemo:/>" not in line:
                cfg_ser.read_until(b"mmwDemo:/>")
            raise RuntimeError(f"Radar error on 'sync {seq}': {buf.strip()}")

    raise TimeoutError(f"Timed out waiting for SYNC {seq} on CFG port. Buffer: {buf!r}")


def sample_dsp_sync_burst(
    cfg_ser: serial.Serial,
    next_seq: int,
    samples: int = 3,
) -> tuple[dict | None, int]:
    """
    Query `sync` `samples` times and return the minimum-RTT sample (least scheduling/frame jitter).
    """
    best: dict | None = None
    seq = next_seq
    for _ in range(samples):
        sample = query_dsp_sync(cfg_ser, seq)
        seq += 1
        if sample is None:
            return None, seq
        if best is None or sample["rtt_us"] < best["rtt_us"]:
            best = sample
    return best, seq


def unwrap_dsp_cycles(
    cycles_32: np.ndarray,
    approx_times_us: np.ndarray,
    nominal_hz: float = DSS_CLOCK_HZ,
) -> np.ndarray:
    """
    Unwrap 32-bit DSP TSCL values into a continuous 64-bit timeline using arrival-time guidance
    so even multi-wrap gaps (>7.16 s) unwrap cleanly.
    """
    wrap = 1 << 32
    half_wrap = wrap // 2
    ticks_per_us = nominal_hz / 1_000_000.0

    unwrapped = np.zeros(len(cycles_32), dtype=np.uint64)
    unwrapped[0] = np.uint64(int(cycles_32[0]))
    for i in range(1, len(cycles_32)):
        c_exp = int(unwrapped[i - 1]) + round(
            float(approx_times_us[i] - approx_times_us[i - 1]) * ticks_per_us
        )
        delta = (int(cycles_32[i]) - c_exp) % wrap
        if delta >= half_wrap:
            delta -= wrap
        unwrapped[i] = np.uint64(c_exp + delta)
    return unwrapped


def reestimate_timestamps_from_sync(
    frame_cycles_unwrapped: np.ndarray,
    pkt_times_us: np.ndarray,
    sync_points: list[dict],
    nominal_hz: float = DSS_CLOCK_HZ,
) -> tuple[np.ndarray, float, str]:
    """
    Map unwrapped 64-bit DSP TSCL frame timestamps to PTP microseconds using `sync` anchor points.
    Returns (timestamps_us, estimated_dss_clock_hz, sync_method).
    """
    wrap = 1 << 32
    half_wrap = wrap // 2
    ticks_per_us = nominal_hz / 1_000_000.0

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
        sp["dss_span_cycles"] = span_cycles
        sp["dss_cycles_unwrapped"] = c_exp + delta

    c_arr = np.array([sp["dss_cycles_unwrapped"] for sp in sync_points], dtype=np.float64)
    t_arr = np.array([sp["sync_us"] for sp in sync_points], dtype=np.float64)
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
                if abs(fitted_hz - nominal_hz) / nominal_hz < 0.005:
                    intercept_us = t_ref + dt_mean - slope_us_per_cycle * dc_mean
                    timestamps_us = np.round(
                        intercept_us + (frame_cycles_unwrapped.astype(np.float64) - c_ref) * slope_us_per_cycle
                    ).astype(np.int64)
                    return timestamps_us, fitted_hz, "dsp_sync_linear_fit"

    slope_us_per_cycle = 1_000_000.0 / nominal_hz
    offset_us = float(np.mean(t_arr - dc * slope_us_per_cycle))
    timestamps_us = np.round(
        offset_us + (frame_cycles_unwrapped.astype(np.float64) - c_ref) * slope_us_per_cycle
    ).astype(np.int64)
    return timestamps_us, nominal_hz, "dsp_sync_offset"


# Parse a single radar packet into (frame_number, dsp_cpu_cycles, points[N, 4]).
def parse_packet(pkt: bytes) -> tuple[int, int, np.ndarray]:
    _, _, _, _, frame_num, cpu_cycles, num_obj, num_tlvs, _ = struct.unpack_from(
        HEADER_FMT, pkt, 0
    )
    offset = HEADER_SIZE
    pts = np.empty((0, 4), dtype=np.float32)

    # TLVs follow the fixed header; ignore unrelated TLV types.
    for _ in range(num_tlvs):
        if offset + TLV_HEADER_SIZE > len(pkt):
            break
        tlv_type, tlv_len = struct.unpack_from(TLV_HEADER_FMT, pkt, offset)
        offset += TLV_HEADER_SIZE
        if tlv_type == TLV_DETECTED_POINTS and num_obj > 0:
            # Each detected point is four little-endian float32 values (x, y, z, v)
            pts = np.frombuffer(pkt[offset : offset + tlv_len], dtype="<f4").reshape(num_obj, 4).copy()
        offset += tlv_len

    return frame_num, cpu_cycles, pts


def record(
    cfg: dict,
    out_dir: Path,
    duration_s: float,
    start_us: int | None = None,
    send_config: bool = True,
    label: str | None = None,
    sync_interval_s: float = 2.0,
) -> pl.DataFrame:
    """
    Configure the radar, calibrate UART RTT, wait until `start_us` (Unix epoch microseconds),
    record for `duration_s` seconds while sampling DSP `sync` anchors, and save
    radar.parquet + metadata.json to `out_dir`.
    """
    if label is not None:
        label = label.strip()
    else:
        label = ""

    cfg_ser = serial.Serial(cfg["cfg_port"], baudrate=cfg["cfg_baudrate"], timeout=1.0)
    data_ser = serial.Serial(cfg["data_port"], baudrate=cfg["data_baudrate"], timeout=0.05)

    sync_points: list[dict] = []
    sync_seq = 1
    sync_supported = True

    try:
        chirp_meta = send_cfg(cfg_ser, cfg["profile_cfg"], send_config)
        data_ser.reset_input_buffer()
        one_way_us = measure_one_way_delay_us(cfg_ser, samples=cfg["rtt_samples"])
        print(f"[SYNC] Estimated one-way UART delay: {one_way_us} us")

        reader = PacketReader(data_ser)
        reader.start()

        if start_us is None:
            start_us = now_us() + 200_000

        start_str = datetime.fromtimestamp(start_us / 1_000_000).strftime("%H:%M:%S.%f")
        fire_us = start_us - one_way_us - 604 # 604 us is the average estimated time between sending sensorStart and the first frame trigger 
        if fire_us < now_us():
            raise RuntimeError(f"start_us ({start_str}) is already in the past!")

        print(f"[SYNC] Waiting to start '{cfg['name']}' at {start_str} = {fire_us} us for {duration_s}s...")
        while now_us() < fire_us - 1_000:
            time.sleep(0.001)
        while now_us() < fire_us:
            pass

        cfg_ser.reset_input_buffer()
        if send_config:
            cfg_ser.write(b"sensorStart\n")
        else:
            cfg_ser.write(b"sensorStart 0\n")

        # Read firmware-reported startup delay (200 MHz MSS R4F cycles) between CLI trigger and Frame 1
        sync_start_cycles = read_sync_start_cycles(cfg_ser, timeout_s=1.0)
        startup_delay_us = sync_start_cycles / (MSS_CLOCK_HZ / 1_000_000.0)
        print(
            f"[SYNC] Started recording (SYNC_START_CYCLES={sync_start_cycles} -> "
            f"{startup_delay_us:.1f} us init delay)"
        )


        if startup_delay_us < 604:
            # we started too late, send a warning message
            print(
                f"[WARN] Started too late! Estimated startup delay {startup_delay_us:.1f} us < 604 us. "
                "Some frames at the beginning may not have been captured."
            )
        elif startup_delay_us > 604:
            # we started too early, captures runs for a bit longer
            print(
                f"[WARN] Started too early! Estimated startup delay {startup_delay_us:.1f} us > 604 us."
                "Still capturing the requested duration of frames. Some frames at the start may be discarded."
            )

        best_sync, sync_seq = sample_dsp_sync_burst(cfg_ser, sync_seq, samples=3)
        if best_sync is None:
            sync_supported = False
            print("[WARN] Firmware does not support 'sync' CLI command; falling back to SYNC_START_CYCLES.")
        else:
            sync_points.append(best_sync)

        end_us = start_us + int(duration_s * 1_000_000)
        sync_interval_us = int(sync_interval_s * 1_000_000) if sync_interval_s > 0 else 0
        next_sync_us = now_us() + sync_interval_us
        while now_us() < end_us:
            cur_us = now_us()
            if (
                sync_supported
                and sync_interval_us > 0
                and cur_us >= next_sync_us
                and (end_us - cur_us) > 50_000
            ):
                best_sync, sync_seq = sample_dsp_sync_burst(cfg_ser, sync_seq, samples=3)
                if best_sync is None:
                    sync_supported = False
                else:
                    sync_points.append(best_sync)
                next_sync_us = now_us() + sync_interval_us
            time.sleep(0.001)

        cfg_ser.write(b"sensorStop\n")
        cfg_ser.read_until(b"mmwDemo:/>")
        time.sleep(0.1)
        reader.stop_event.set()
        reader.join(timeout=1.0)

        if sync_supported:
            best_sync, sync_seq = sample_dsp_sync_burst(cfg_ser, sync_seq, samples=5)
            if best_sync is not None:
                sync_points.append(best_sync)
    finally:
        cfg_ser.close()
        data_ser.close()

    if not reader.packets:
        raise RuntimeError("No frames captured! Check COM ports and 5V/3A power supply.")

    pkt_times_us = np.array([ts for ts, _ in reader.packets], dtype=np.float64)
    parsed = [parse_packet(pkt) for _, pkt in reader.packets]

    # Extract and unwrap 32-bit DSP frame-start cycle counts (600 MHz TSCL, wraps every ~7.16 s)
    cycles = np.array([p[1] for p in parsed], dtype=np.uint64)
    unwrapped = unwrap_dsp_cycles(cycles, pkt_times_us, nominal_hz=DSS_CLOCK_HZ)

    frame_period_us = chirp_meta["frame_period_ms"] * 1_000.0
    if sync_points:
        timestamps_us, estimated_dss_hz, sync_method = reestimate_timestamps_from_sync(
            unwrapped, pkt_times_us, sync_points, nominal_hz=DSS_CLOCK_HZ
        )
        first_frame_start_us = float(timestamps_us[0])
        print(
            f"[SYNC] Re-estimated {len(timestamps_us)} frame timestamps via {sync_method} "
            f"({len(sync_points)} anchors, est_dss_hz={estimated_dss_hz:.3f})"
        )
    else:
        # Fallback: anchor Frame 1 to `fire_us + one_way_us + startup_delay_us`.
        first_frame_num = parsed[0][0]
        first_frame_start_us = (
            fire_us
            + one_way_us
            + startup_delay_us
            + (first_frame_num - 1) * frame_period_us
        )
        timestamps_us = np.round(
            first_frame_start_us
            + (unwrapped - unwrapped[0]).astype(np.float64) * 1_000_000.0 / DSS_CLOCK_HZ
        ).astype(np.int64)
        estimated_dss_hz = DSS_CLOCK_HZ
        sync_method = "sync_start_cycles_fallback"

    rows = [
        {
            "timestamp_us": int(ts),
            "frame_number": int(fnum),
            "num_points": int(len(pts)),
            "label": label,
            "points": pts.tolist(),  # [num_points, 4] -> (x, y, z, v)
        }
        for ts, (fnum, _, pts) in zip(timestamps_us, parsed)
    ]

    df = pl.DataFrame(
        rows,
        schema={
            "timestamp_us": pl.Int64,
            "frame_number": pl.UInt32,
            "num_points": pl.UInt16,
            "label": pl.String,
            "points": pl.List(pl.List(pl.Float32)),
        },
    )

    # Frame-number gaps indicate frames that were not captured.
    dropped = int((df["frame_number"].diff().drop_nulls() - 1).sum()) if len(df) > 1 else 0
    if dropped > 0:
        print(f"[WARN] Dropped {dropped} frames!")


    # save the data
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "radar.parquet"
    meta_path = out_dir / "metadata.json"

    df.write_parquet(parquet_path)

    # Store acquisition settings alongside the data so the recording is reproducible.
    metadata = {
        "name": cfg["name"],
        "cfg_port": cfg["cfg_port"],
        "data_port": cfg["data_port"],
        "cfg_baudrate": cfg["cfg_baudrate"],
        "data_baudrate": cfg["data_baudrate"],
        "profile_cfg": str(cfg["profile_cfg"]),
        "label": label,
        "chirp_meta": chirp_meta,
        "start_us": start_us,
        "first_frame_start_us": int(round(first_frame_start_us)),
        "duration_s": duration_s,
        "one_way_uart_delay_us": one_way_us,
        "sync_start_cycles": sync_start_cycles,
        "startup_delay_us": round(startup_delay_us, 3),
        "mss_clock_hz": MSS_CLOCK_HZ,
        "dss_clock_hz": DSS_CLOCK_HZ,
        "estimated_dss_clock_hz": estimated_dss_hz,
        "sync_method": sync_method,
        "sync_samples": sync_points,
        "total_frames": len(df),
        "dropped_frames": dropped,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"[SAVE] Wrote {len(df)} frames to {parquet_path} and {meta_path} (dropped: {dropped})")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record TI IWR1843BOOST 4D point clouds to Parquet")
    parser.add_argument("--config", type=Path, default=Path("radar_config.toml"), help="TOML config file")
    parser.add_argument("--out-dir", type=Path, default=Path("dataset/run_01"), help="Output directory")
    parser.add_argument("--duration", type=float, default=10.0, help="Recording duration in seconds")
    parser.add_argument("--start-us", type=int, default=None, help="Optional PTP Unix epoch start (us)")
    parser.add_argument("--label", type=str, default=None, help="Activity label to store with every frame")
    parser.add_argument("--skip-config", action="store_true", help="disable sending radar config to CFG port")
    parser.add_argument(
        "--sync-interval",
        type=float,
        default=2.0,
        help="Seconds between periodic `sync` CLI queries during recording (0 to disable periodic)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    record(
        cfg=cfg,
        out_dir=args.out_dir,
        duration_s=args.duration,
        start_us=args.start_us,
        send_config=not args.skip_config,
        label=args.label,
        sync_interval_s=args.sync_interval,
    )
