"""UART serial protocol helpers, packet framing thread, and TLV parser."""

from __future__ import annotations

import struct
import threading
import time

import numpy as np
import serial

from .config import (
    _HEADER_FMT,
    _HEADER_SIZE,
    _MAGIC_WORD,
    _STOP_SETTLE_S,
    _TLV_DETECTED_POINTS,
    _TLV_HEADER_FMT,
    _TLV_HEADER_SIZE,
    RadarConfig,
    RadarError,
    RadarProfile,
)
from .sync import now_us


class _PacketReader(threading.Thread):
    """Background daemon thread that drains the UART data port into complete packets.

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
