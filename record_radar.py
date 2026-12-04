"""
Standalone TI IWR1843BOOST 4D point cloud recorder (x, y, z, doppler).
Loads settings from radar_config.toml, aligns with a PTP-disciplined system clock
via UART RTT calibration + 200 MHz CPU cycle counter, and writes radar.parquet + metadata.json.
Can be run directly via CLI or imported (`load_config`, `record`, `now_us`) from another script.
"""

import argparse
import json
from pathlib import Path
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
R4F_CLOCK_HZ = 200_000_000.0 # 200 MHz CPU cycle counter frequency for the IWR1843BOOST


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
            meta["num_adc_samples"] = int(parts[10])
        elif line.startswith("frameCfg"):
            meta["num_loops"] = int(parts[3])
            meta["frame_period_ms"] = float(parts[5])
            meta["fps"] = round(1000.0 / meta["frame_period_ms"], 2)
    return meta


# run packet reader in a separate thread 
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


def send_cfg(cfg_ser: serial.Serial, cfg_path: Path) -> dict:
    chirp_meta = parse_cfg_metadata(cfg_path)
    # Stop any previous run and discard stale responses before configuring.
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

# parse a single radar packet into frame number, CPU cycles, and detected points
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
) -> pl.DataFrame:
    """
    Configure the radar, calibrate UART RTT, wait until `start_us` (Unix epoch microseconds),
    record for `duration_s` seconds, and save radar.parquet + metadata.json to `out_dir`.
    """
    cfg_ser = serial.Serial(cfg["cfg_port"], baudrate=cfg["cfg_baudrate"], timeout=1.0)
    data_ser = serial.Serial(cfg["data_port"], baudrate=cfg["data_baudrate"], timeout=0.05)

    try:
        chirp_meta = send_cfg(cfg_ser, cfg["profile_cfg"])
        data_ser.reset_input_buffer()
        # UART command timing is offset by the estimated delay when choosing when to start.
        one_way_us = measure_one_way_delay_us(cfg_ser, samples=cfg["rtt_samples"])
        print(f"[SYNC] Estimated one-way UART delay: {one_way_us} us")

        reader = PacketReader(data_ser)
        reader.start()

        if start_us is None:
            start_us = now_us() + 200_000

        start_str = datetime.fromtimestamp(start_us / 1_000_000).strftime("%H:%M:%S.%f")
        fire_us = start_us - one_way_us
        if fire_us < now_us():
            raise RuntimeError(f"start_us ({start_str}) is already in the past!")

        print(f"[SYNC] Waiting to start '{cfg['name']}' at {start_str} us for {duration_s}s...")
        # Sleep for the coarse wait, then spin briefly for a tighter start time.
        while now_us() < fire_us - 1_000:
            time.sleep(0.001)
        while now_us() < fire_us:
            pass
        cfg_ser.write(b"sensorStart\n")
        print(f"[SYNC] Started recording")

        end_us = start_us + int(duration_s * 1_000_000)
        while now_us() < end_us:
            time.sleep(0.001)

        cfg_ser.write(b"sensorStop\n")
        time.sleep(0.1)
        reader.stop_event.set()
        reader.join(timeout=1.0)
    finally:
        cfg_ser.close()
        data_ser.close()

    parsed = [parse_packet(pkt) for _, pkt in reader.packets]
    if not parsed:
        raise RuntimeError("No frames captured! Check COM ports and 5V/3A power supply.")

    cycles = np.array([p[1] for p in parsed], dtype=np.uint64)
    unwrapped = np.zeros_like(cycles)
    unwrapped[0] = cycles[0]
    offset = np.uint64(0)
    # The 32-bit radar counter wraps. Detect wraparounds (whenever previous cycle is larger than the current cycle) and unwrap to a continuous 64-bit counter for timestamping. 
    for i in range(1, len(cycles)):
        if cycles[i] < cycles[i - 1]:
            offset += np.uint64(1 << 32)
        unwrapped[i] = cycles[i] + offset

    # Convert counter ticks to microseconds relative to the scheduled start time.
    timestamps_us = start_us + np.round(
        (unwrapped - unwrapped[0]).astype(np.float64) * 1_000_000.0 / R4F_CLOCK_HZ
    ).astype(np.int64)

    # Keep one row per frame, with points represented as [x, y, z, v] tuples.
    rows = [
        {
            "timestamp_us": int(ts),
            "frame_number": int(fnum),
            "num_points": int(len(pts)),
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
        "chirp_meta": chirp_meta,
        "start_us": start_us,
        "duration_s": duration_s,
        "one_way_uart_delay_us": one_way_us,
        "total_frames": len(df),
        "dropped_frames": dropped,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"[SAVE] Wrote {len(df)} frames to {parquet_path} and {meta_path} (dropped: {dropped})")
    return df


if __name__ == "__main__":
    # Expose configuration, destination, duration, and optional delayed start on the CLI.
    parser = argparse.ArgumentParser(description="Record TI IWR1843BOOST 4D point clouds to Parquet")
    parser.add_argument("--config", type=Path, default=Path("radar_config.toml"), help="TOML config file")
    parser.add_argument("--out-dir", type=Path, default=Path("dataset/run_01"), help="Output directory")
    parser.add_argument("--duration", type=float, default=10.0, help="Recording duration in seconds")
    parser.add_argument("--start-us", type=int, default=None, help="Optional PTP Unix epoch start (us)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    record(
        cfg=cfg,
        out_dir=args.out_dir,
        duration_s=args.duration,
        start_us=args.start_us,
    )
