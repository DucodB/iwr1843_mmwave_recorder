"""
Low-level serial driver, TLV parser (4D Point Cloud: x, y, z, Doppler),
UART RTT clock offset calibrator, and cycle-accurate timestamp reconstructor
for TI IWR1843BOOST (mmWave SDK 3.x). Cross-platform (Windows & Linux).
"""

from pathlib import Path
import struct
import threading
import time

import numpy as np
import serial

# TI mmWave SDK 3.x Out-of-Box Demo Constants
MAGIC_WORD = b"\x02\x01\x04\x03\x06\x05\x08\x07"
HEADER_FMT = "<Q8I"  # magic(8), version, totalPacketLen, platform, frameNumber, timeCpuCycles, numDetectedObj, numTLVs, subFrameNumber
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 40 bytes
TLV_HEADER_FMT = "<2I"  # type, length
TLV_HEADER_SIZE = struct.calcsize(TLV_HEADER_FMT)  # 8 bytes

TLV_DETECTED_POINTS = 1

# IWR1843 Arm Cortex-R4F CPU clock frequency (200 MHz -> 5 ns per cycle)
R4F_CLOCK_HZ = 200_000_000.0


def now_us() -> int:
    """Return current system Unix epoch time in integer microseconds (Windows & Linux)."""
    return time.time_ns() // 1_000


def parse_cfg_metadata(cfg_path: Path) -> dict:
    """Extract chirp geometry (frame period, FPS, ADC samples) from .cfg."""
    meta = {
        "frame_period_ms": None,
        "fps": None,
        "num_adc_samples": 256,
        "num_tx": 3,
        "num_loops": 16,
    }
    with open(cfg_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue
            parts = line.split()
            if line.startswith("channelCfg"):
                tx_mask = int(parts[2])
                meta["num_tx"] = bin(tx_mask).count("1")
            elif line.startswith("profileCfg"):
                meta["num_adc_samples"] = int(parts[10])
            elif line.startswith("frameCfg"):
                meta["num_loops"] = int(parts[3])
                meta["frame_period_ms"] = float(parts[5])
                meta["fps"] = round(1000.0 / meta["frame_period_ms"], 2)
                if int(parts[6]) != 1:
                    raise ValueError(f"Expected triggerSelect=1 in frameCfg, got {parts[6]}")

    if meta["frame_period_ms"] is None:
        raise ValueError("No frameCfg command found in .cfg file.")
    return meta


def send_cfg_without_start(cfg_ser: serial.Serial, cfg_path: Path) -> dict:
    """Send all configuration commands except sensorStart/sensorStop and return chirp metadata."""
    meta = parse_cfg_metadata(cfg_path)
    cfg_ser.reset_input_buffer()

    with open(cfg_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue
            if line.startswith("sensorStop") or line.startswith("sensorStart"):
                continue

            cfg_ser.write((line + "\n").encode("ascii"))
            resp = cfg_ser.read_until(b"mmwDemo:/>").decode("ascii", errors="ignore")
            if "Error" in resp:
                raise RuntimeError(f"Radar CLI error on '{line}': {resp.strip()}")

    return meta


def measure_uart_rtt_us(cfg_ser: serial.Serial, samples: int = 20) -> int:
    """Measure median one-way UART command latency in microseconds."""
    cfg_ser.reset_input_buffer()
    cfg_ser.write(b"\n")
    cfg_ser.read_until(b"mmwDemo:/>")

    rtts_us = []
    for _ in range(samples):
        t0 = time.time_ns()
        cfg_ser.write(b"\n")
        resp = cfg_ser.read_until(b"mmwDemo:/>")
        t1 = time.time_ns()
        if b"mmwDemo:/>" in resp:
            rtts_us.append((t1 - t0) // 1_000)
        time.sleep(0.002)

    if not rtts_us:
        raise RuntimeError("Failed to measure UART RTT on CFG_port.")

    median_rtt = int(np.median(rtts_us))
    one_way_us = median_rtt // 2
    print(f"[SYNC] UART RTT median: {median_rtt} us -> estimated one-way delay: {one_way_us} us")
    return one_way_us


def parse_tlv_packet(packet: bytes):
    """Extract header fields and detected 4D point cloud (x, y, z, doppler) from a TLV packet."""
    (
        _,
        _,
        _,
        _,
        frame_num,
        cpu_cycles,
        num_obj,
        num_tlvs,
        _,
    ) = struct.unpack_from(HEADER_FMT, packet, 0)

    offset = HEADER_SIZE
    xyz_doppler = None

    for _ in range(num_tlvs):
        if offset + TLV_HEADER_SIZE > len(packet):
            break
        tlv_type, tlv_len = struct.unpack_from(TLV_HEADER_FMT, packet, offset)
        offset += TLV_HEADER_SIZE
        payload = packet[offset : offset + tlv_len]
        offset += tlv_len

        if tlv_type == TLV_DETECTED_POINTS and num_obj > 0:
            xyz_doppler = np.frombuffer(payload, dtype="<f4").reshape(num_obj, 4).copy()

    if xyz_doppler is None:
        xyz_doppler = np.empty((0, 4), dtype=np.float32)

    return frame_num, cpu_cycles, xyz_doppler


class RadarReader(threading.Thread):
    """Background reader thread that stamps magic-word arrival and buffers packets."""

    def __init__(self, data_ser: serial.Serial):
        super().__init__(daemon=True)
        self.data_ser = data_ser
        self.stop_event = threading.Event()
        self.raw_frames = []

    def run(self):
        buf = bytearray()
        while not self.stop_event.is_set():
            chunk = self.data_ser.read(self.data_ser.in_waiting or 1)
            if not chunk:
                continue
            read_ts_us = now_us()
            buf.extend(chunk)

            while True:
                idx = buf.find(MAGIC_WORD)
                if idx == -1:
                    if len(buf) > 7:
                        del buf[:-7]
                    break

                if idx > 0:
                    del buf[:idx]

                if len(buf) < HEADER_SIZE:
                    break

                total_len = struct.unpack_from("<I", buf, 12)[0]
                if total_len < HEADER_SIZE or total_len > 65536:
                    del buf[:8]
                    continue

                if len(buf) < total_len:
                    break

                packet = bytes(buf[:total_len])
                del buf[:total_len]
                self.raw_frames.append((read_ts_us, packet))


def reconstruct_timestamps_us(
    parsed_frames: list[dict], scheduled_start_us: int
) -> np.ndarray:
    """Reconstruct jitter-free Unix epoch timestamps (in microseconds) from 200 MHz timeCpuCycles."""
    n = len(parsed_frames)
    if n == 0:
        return np.array([], dtype=np.int64)

    raw_cycles = np.array([f["cpu_cycles"] for f in parsed_frames], dtype=np.uint64)
    unwrapped_cycles = np.zeros(n, dtype=np.uint64)
    unwrapped_cycles[0] = raw_cycles[0]
    wrap_offset = np.uint64(0)
    for i in range(1, n):
        if raw_cycles[i] < raw_cycles[i - 1]:
            wrap_offset += np.uint64(1 << 32)
        unwrapped_cycles[i] = raw_cycles[i] + wrap_offset

    rel_us = np.round(
        (unwrapped_cycles - unwrapped_cycles[0]).astype(np.float64)
        * 1_000_000.0
        / R4F_CLOCK_HZ
    ).astype(np.int64)

    frame_timestamps_us = scheduled_start_us + rel_us

    arrivals_us = np.array([f["arrival_us"] for f in parsed_frames], dtype=np.int64)
    usb_latencies_ms = (arrivals_us - frame_timestamps_us) / 1000.0
    print(
        f"[SYNC] USB arrival latency relative to reconstructed frame time: "
        f"min={usb_latencies_ms.min():.2f} ms, median={np.median(usb_latencies_ms):.2f} ms, "
        f"max={usb_latencies_ms.max():.2f} ms"
    )
    return frame_timestamps_us
