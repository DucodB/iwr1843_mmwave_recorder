"""
Sensession-style session wrapper for TI IWR1843BOOST mmWave 4D Point Cloud capture
(Windows & Linux, Python 3.10+).
Outputs radar.parquet with:
  - timestamp_us (int64): PTP-aligned Unix epoch microseconds
  - frame_number (uint32): Monotonic radar frame counter
  - receiver_name (string): Device identifier
  - num_points (uint16): Number of detected points in this frame
  - points (list[list[float32]]): [num_points, 4] -> (x, y, z, doppler_mps)
"""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

import numpy as np
import polars as pl
import serial

from iwr1843_recorder import (
    RadarReader,
    measure_uart_rtt_us,
    now_us,
    parse_tlv_packet,
    reconstruct_timestamps_us,
    send_cfg_without_start,
)


@dataclass
class IWR1843Config:
    name: str = "iwr1843_front"
    cfg_port: str = "COM4"
    data_port: str = "COM5"
    cfg_baudrate: int = 115200
    data_baudrate: int = 921600
    profile_cfg: Path = Path("indoor_4cm.cfg")
    rtt_samples: int = 20

    @classmethod
    def from_toml(cls, toml_path: Path, section: str = "radar") -> "IWR1843Config":
        with open(toml_path, "rb") as f:
            raw = tomllib.load(f)

        data = raw.get(section, raw)
        profile = Path(data.get("profile_cfg", "indoor_4cm.cfg"))
        if not profile.is_absolute():
            profile = (toml_path.parent / profile).resolve()

        return cls(
            name=data.get("name", "iwr1843_front"),
            cfg_port=data.get("cfg_port", "COM4"),
            data_port=data.get("data_port", "COM5"),
            cfg_baudrate=int(data.get("cfg_baudrate", 115200)),
            data_baudrate=int(data.get("data_baudrate", 921600)),
            profile_cfg=profile,
            rtt_samples=int(data.get("rtt_samples", 20)),
        )


class IWR1843Receiver:
    def __init__(self, config: IWR1843Config):
        self.config = config
        self.cfg_ser: serial.Serial | None = None
        self.data_ser: serial.Serial | None = None
        self.reader: RadarReader | None = None
        self.one_way_us: int = 0
        self.chirp_meta: dict = {}
        self.scheduled_start_us: int = 0

    def setup(self):
        print(f"[INIT] Connecting to CFG={self.config.cfg_port}, DATA={self.config.data_port}")

        self.cfg_ser = serial.Serial(
            self.config.cfg_port, baudrate=self.config.cfg_baudrate, timeout=1.0
        )
        self.data_ser = serial.Serial(
            self.config.data_port, baudrate=self.config.data_baudrate, timeout=0.05
        )

        self.cfg_ser.write(b"sensorStop\n")
        time.sleep(0.1)
        self.cfg_ser.reset_input_buffer()
        self.data_ser.reset_input_buffer()

        self.chirp_meta = send_cfg_without_start(self.cfg_ser, self.config.profile_cfg)
        self.one_way_us = measure_uart_rtt_us(self.cfg_ser, samples=self.config.rtt_samples)

    def start(self, start_epoch_us: int):
        assert self.cfg_ser and self.data_ser, "Call setup() before start()"
        self.scheduled_start_us = start_epoch_us
        self.reader = RadarReader(self.data_ser)
        self.reader.start()

        fire_time_us = start_epoch_us - self.one_way_us
        wait_us = fire_time_us - now_us()
        if wait_us < 0:
            raise RuntimeError(f"Scheduled start time {start_epoch_us} is already in the past!")

        if wait_us > 2_000:
            time.sleep((wait_us - 1_500) / 1_000_000.0)
        while now_us() < fire_time_us:
            pass

        self.cfg_ser.write(b"sensorStart\n")

    def stop(self) -> pl.DataFrame:
        assert self.cfg_ser and self.data_ser and self.reader
        self.cfg_ser.write(b"sensorStop\n")
        time.sleep(0.1)
        self.reader.stop_event.set()
        self.reader.join(timeout=1.0)

        self.cfg_ser.close()
        self.data_ser.close()

        parsed = []
        for arrival_us, pkt in self.reader.raw_frames:
            fnum, cycles, xyz_doppler = parse_tlv_packet(pkt)
            parsed.append(
                {
                    "arrival_us": arrival_us,
                    "frame_number": fnum,
                    "cpu_cycles": cycles,
                    "xyz_doppler": xyz_doppler,
                }
            )

        if len(parsed) > 1:
            fnums = np.array([f["frame_number"] for f in parsed])
            dropped = int(np.sum(np.diff(fnums) - 1))
            if dropped > 0:
                print(f"[WARN] Detected {dropped} dropped radar frames!")

        timestamps_us = reconstruct_timestamps_us(parsed, self.scheduled_start_us)

        rows = []
        for frame, ts in zip(parsed, timestamps_us):
            pts = frame["xyz_doppler"]
            rows.append(
                {
                    "timestamp_us": int(ts),
                    "frame_number": int(frame["frame_number"]),
                    "receiver_name": self.config.name,
                    "num_points": int(len(pts)),
                    "points": pts.tolist(),  # [num_points, 4] -> (x, y, z, doppler)
                }
            )

        schema = {
            "timestamp_us": pl.Int64,
            "frame_number": pl.UInt32,
            "receiver_name": pl.String,
            "num_points": pl.UInt16,
            "points": pl.List(pl.List(pl.Float32)),
        }

        if not rows:
            return pl.DataFrame(schema=schema)

        return pl.DataFrame(rows, schema=schema)


def run_radar_session(
    session_dir: Path,
    config: IWR1843Config,
    duration_s: float,
    start_epoch_us: int | None = None,
) -> pl.DataFrame:
    session_dir.mkdir(parents=True, exist_ok=True)
    radar = IWR1843Receiver(config)
    radar.setup()

    if start_epoch_us is None:
        start_epoch_us = now_us() + 200_000

    print(f"[SYNC] Starting {config.name} at {start_epoch_us} us for {duration_s}s...")
    radar.start(start_epoch_us)
    end_us = start_epoch_us + int(duration_s * 1_000_000)
    while now_us() < end_us:
        time.sleep(0.05)

    df = radar.stop()
    df.write_parquet(session_dir / "radar.parquet")

    meta = {
        "receiver": asdict(config) | {"profile_cfg": str(config.profile_cfg)},
        "chirp_meta": radar.chirp_meta,
        "start_epoch_us": start_epoch_us,
        "duration_s": duration_s,
        "one_way_uart_delay_us": radar.one_way_us,
        "total_frames": len(df),
    }
    (session_dir / "radar_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[SAVE] Wrote {len(df)} frames to {session_dir / 'radar.parquet'}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sensession-style IWR1843 capture runner")
    parser.add_argument("--config-toml", type=Path, default=Path("radar_config.toml"))
    parser.add_argument("--name", default=None)
    parser.add_argument("--cfg-port", default=None)
    parser.add_argument("--data-port", default=None)
    parser.add_argument("--cfg", type=Path, default=None)
    parser.add_argument("--session-dir", type=Path, default=Path("dataset/session_01"))
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--start-us", type=int, default=None)
    args = parser.parse_args()

    cfg = IWR1843Config.from_toml(args.config_toml) if args.config_toml.exists() else IWR1843Config()
    if args.name is not None:
        cfg.name = args.name
    if args.cfg_port is not None:
        cfg.cfg_port = args.cfg_port
    if args.data_port is not None:
        cfg.data_port = args.data_port
    if args.cfg is not None:
        cfg.profile_cfg = args.cfg

    run_radar_session(
        session_dir=args.session_dir,
        config=cfg,
        duration_s=args.duration,
        start_epoch_us=args.start_us,
    )
