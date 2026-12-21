"""Recording result/metadata dataclasses and `.npz`/`.json` persistence."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class RecordingMetadata:
    """Acquisition, hardware, profile, and synchronization metadata for a recording.

    Stored separately from the ``.npz`` frame arrays as a formatted JSON file.

    Attributes:
        name: Human-readable radar unit identifier.
        cfg_port: Serial port used for the radar CLI/configuration UART.
        data_port: Serial port used for the radar binary data UART.
        cfg_baudrate: Baud rate used on ``cfg_port``.
        data_baudrate: Baud rate used on ``data_port``.
        profile_path: Source path string for the ``.cfg`` profile, or ``None``.
        label: Activity or session label attached to the recording.
        chirp_meta: Dictionary of chirp and frame timing parameters.
        start_us: Requested recording start time in Unix epoch microseconds.
        end_us: Scheduled recording end time in Unix epoch microseconds.
        first_frame_start_us: Computed timestamp of the first captured frame.
        duration_s: Requested recording duration in seconds.
        one_way_uart_delay_us: Estimated one-way UART delay in microseconds.
        sync_start_cycles: Firmware-reported ``SYNC_START_CYCLES`` count.
        startup_delay_us: Measured startup delay in microseconds.
        startup_delay_estimate_us: Configured startup delay estimate in microseconds.
        mss_clock_hz: MSS Cortex-R4F counter frequency in Hz.
        dss_clock_hz: DSS C674x TSCL counter frequency in Hz.
        total_frames: Total number of frames saved in the recording.
        dropped_frames: Missing frames inferred from sequence-number gaps.
        trimmed_to_window: Whether frames were trimmed to ``[start_us, end_us]``.
        sync_method: Timestamp alignment method used (``"sync_start_cycles"``,
            ``"dsp_sync_offset"``, or ``"dsp_sync_linear_fit"``).
        sync_anchors: Number of firmware ``sync`` anchor samples collected.
        estimated_dss_clock_hz: Fitted DSS TSCL clock frequency in Hz when
            ``sync`` anchors were used, or ``None`` otherwise.
        metadata_path: Path where the JSON metadata file was saved or loaded
            from, or ``None``.
    """

    name: str
    cfg_port: str
    data_port: str
    cfg_baudrate: int
    data_baudrate: int
    profile_path: str | None
    label: str
    chirp_meta: dict[str, Any]
    start_us: int
    end_us: int
    first_frame_start_us: int
    duration_s: float
    one_way_uart_delay_us: int
    sync_start_cycles: int
    startup_delay_us: float
    startup_delay_estimate_us: float
    mss_clock_hz: float
    dss_clock_hz: float
    total_frames: int
    dropped_frames: int
    trimmed_to_window: bool
    sync_method: str = "sync_start_cycles"
    sync_anchors: int = 0
    estimated_dss_clock_hz: float | None = None
    metadata_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return metadata fields (excluding ``metadata_path``) as a JSON dict."""
        return {
            "name": self.name,
            "cfg_port": self.cfg_port,
            "data_port": self.data_port,
            "cfg_baudrate": self.cfg_baudrate,
            "data_baudrate": self.data_baudrate,
            "profile_path": self.profile_path,
            "label": self.label,
            "chirp_meta": self.chirp_meta,
            "start_us": self.start_us,
            "end_us": self.end_us,
            "first_frame_start_us": self.first_frame_start_us,
            "duration_s": self.duration_s,
            "one_way_uart_delay_us": self.one_way_uart_delay_us,
            "sync_start_cycles": self.sync_start_cycles,
            "startup_delay_us": self.startup_delay_us,
            "startup_delay_estimate_us": self.startup_delay_estimate_us,
            "mss_clock_hz": self.mss_clock_hz,
            "dss_clock_hz": self.dss_clock_hz,
            "total_frames": self.total_frames,
            "dropped_frames": self.dropped_frames,
            "trimmed_to_window": self.trimmed_to_window,
            "sync_method": self.sync_method,
            "sync_anchors": self.sync_anchors,
            "estimated_dss_clock_hz": self.estimated_dss_clock_hz,
        }

    def save(self, path: str | Path) -> Path:
        """Write this metadata object as formatted UTF-8 JSON to ``path``.

        Creates parent directories if needed, updates ``self.metadata_path``,
        and returns the resolved path.

        Args:
            path: Destination ``.json`` file path.

        Returns:
            :class:`Path` to the written JSON file.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        self.metadata_path = target
        return target

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        metadata_path: Path | None = None,
    ) -> RecordingMetadata:
        """Construct a :class:`RecordingMetadata` instance from a dictionary.

        Args:
            data: Dictionary containing the metadata fields.
            metadata_path: Optional source path to record on the instance.

        Returns:
            Constructed :class:`RecordingMetadata` instance.
        """
        return cls(
            name=str(data["name"]),
            cfg_port=str(data["cfg_port"]),
            data_port=str(data["data_port"]),
            cfg_baudrate=int(data["cfg_baudrate"]),
            data_baudrate=int(data["data_baudrate"]),
            profile_path=data["profile_path"],
            label=str(data["label"]),
            chirp_meta=dict(data["chirp_meta"]),
            start_us=int(data["start_us"]),
            end_us=int(data["end_us"]),
            first_frame_start_us=int(data["first_frame_start_us"]),
            duration_s=float(data["duration_s"]),
            one_way_uart_delay_us=int(data["one_way_uart_delay_us"]),
            sync_start_cycles=int(data["sync_start_cycles"]),
            startup_delay_us=float(data["startup_delay_us"]),
            startup_delay_estimate_us=float(data["startup_delay_estimate_us"]),
            mss_clock_hz=float(data["mss_clock_hz"]),
            dss_clock_hz=float(data["dss_clock_hz"]),
            total_frames=int(data["total_frames"]),
            dropped_frames=int(data["dropped_frames"]),
            trimmed_to_window=bool(data["trimmed_to_window"]),
            sync_method=str(data.get("sync_method", "sync_start_cycles")),
            sync_anchors=int(data.get("sync_anchors", 0)),
            estimated_dss_clock_hz=(
                float(data["estimated_dss_clock_hz"])
                if data.get("estimated_dss_clock_hz") is not None
                else None
            ),
            metadata_path=metadata_path,
        )

    @classmethod
    def load(cls, path: str | Path) -> RecordingMetadata:
        """Load a :class:`RecordingMetadata` instance from a JSON file.

        Args:
            path: Path to the ``.json`` metadata file.

        Returns:
            Loaded :class:`RecordingMetadata` instance with ``metadata_path`` set.
        """
        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))
        return cls.from_dict(data, metadata_path=source)


@dataclass
class RecordingResult:
    """In-memory and on-disk frame data for a completed radar recording.

    Points are packed in compressed-sparse-row style using ``points`` of shape
    ``(N_total_points, 4)`` and ``point_offsets`` of shape ``(N_frames + 1,)``
    so the saved ``.npz`` archive never requires ``dtype=object`` or pickle.

    Attributes:
        output_path: Path where the ``.npz`` file was saved, or ``None``.
        timestamps_us: ``int64`` frame timestamps in Unix epoch microseconds.
        frame_numbers: ``uint32`` firmware frame sequence numbers.
        num_points: ``uint32`` count of detected points per frame.
        points: ``float32`` array of shape ``(N_total_points, 4)`` storing
            ``(x, y, z, doppler)`` across all frames.
        point_offsets: ``int64`` array of shape ``(N_frames + 1,)`` giving the
            slice bounds ``[offset[i], offset[i + 1])`` in ``points`` for frame ``i``.
        label: Activity or session label attached to the recording.
    """

    output_path: Path | None
    timestamps_us: np.ndarray
    frame_numbers: np.ndarray
    num_points: np.ndarray
    points: np.ndarray
    point_offsets: np.ndarray
    label: str

    @property
    def num_frames(self) -> int:
        """Return the total number of recorded frames."""
        return len(self.timestamps_us)

    def frame_points(self, index: int) -> np.ndarray:
        """Return the ``(M, 4)`` ``float32`` point array for frame ``index``.

        Supports standard negative indexing relative to ``num_frames``.

        Args:
            index: Zero-based frame index.

        Returns:
            View of shape ``(M, 4)`` with dtype ``float32`` containing
            ``(x, y, z, doppler)`` values for the requested frame.

        Raises:
            IndexError: If ``index`` is out of range.
        """
        n_frames = len(self.timestamps_us)
        if index < 0:
            index += n_frames
        if index < 0 or index >= n_frames:
            raise IndexError(f"Frame index {index} out of range for {n_frames} frames.")
        start = int(self.point_offsets[index])
        end = int(self.point_offsets[index + 1])
        return self.points[start:end]

    def iter_frames(self) -> Iterator[tuple[int, int, np.ndarray]]:
        """Iterate over recorded frames yielding ``(ts_us, frame_num, points)``."""
        for i in range(len(self.timestamps_us)):
            yield (
                int(self.timestamps_us[i]),
                int(self.frame_numbers[i]),
                self.frame_points(i),
            )


def _resolve_output_path(
    output_path: str | Path,
    default_filename: str = "radar.npz",
) -> Path:
    """Normalize an output path so it always points to a ``.npz`` file.

    Args:
        output_path: Target file path or existing directory path.
        default_filename: Filename used when ``output_path`` is a directory.

    Returns:
        Resolved :class:`Path` ending in ``.npz``.
    """
    path = Path(output_path)
    if path.exists() and path.is_dir():
        return path / default_filename
    if path.suffix.lower() != ".npz":
        return Path(f"{path}.npz")
    return path


def _resolve_metadata_path(
    npz_path: str | Path,
    metadata_path: str | Path | None = None,
) -> Path:
    """Resolve the path for the ``.json`` metadata file.

    Args:
        npz_path: Path to the associated ``.npz`` recording file.
        metadata_path: Optional explicit metadata file path or directory.

    Returns:
        Resolved :class:`Path` ending in ``.json``.
    """
    default_name = Path(npz_path).with_suffix(".json").name
    if metadata_path is None:
        return Path(npz_path).with_suffix(".json")
    path = Path(metadata_path)
    if path.exists() and path.is_dir():
        return path / default_name
    if path.suffix.lower() != ".json":
        return Path(f"{path}.json")
    return path


def _save_metadata_json(
    metadata: RecordingMetadata,
    metadata_path: str | Path,
) -> Path:
    """Save a :class:`RecordingMetadata` instance as formatted UTF-8 JSON.

    Args:
        metadata: :class:`RecordingMetadata` instance to serialize.
        metadata_path: Destination ``.json`` file path.

    Returns:
        :class:`Path` to the written JSON file.
    """
    path = Path(metadata_path)
    if path.suffix.lower() != ".json":
        path = Path(f"{path}.json")
    return metadata.save(path)


def load_metadata_json(metadata_path: str | Path) -> RecordingMetadata:
    """Load a :class:`RecordingMetadata` instance from a ``.json`` file.

    Args:
        metadata_path: Path to the ``.json`` metadata file.

    Returns:
        Loaded :class:`RecordingMetadata` instance.
    """
    return RecordingMetadata.load(metadata_path)


def _save_recording_npz(
    output_path: str | Path,
    timestamps_us: np.ndarray,
    frame_numbers: np.ndarray,
    points_per_frame: Sequence[np.ndarray],
    label: str = "",
    compressed: bool = False,
) -> RecordingResult:
    """Save recorded radar frames to a pickle-free ``.npz`` archive.

    Args:
        output_path: Destination ``.npz`` file path (or existing directory).
        timestamps_us: 1-D ``int64`` array of frame timestamps (microseconds).
        frame_numbers: 1-D ``uint32`` array of firmware frame numbers.
        points_per_frame: Sequence of ``(M, 4)`` point arrays, one per frame.
        label: Optional activity/session label string.
        compressed: If ``True``, write with ``np.savez_compressed``; otherwise
            use ``np.savez``.

    Returns:
        :class:`RecordingResult` describing the saved frame arrays.
    """
    resolved_path = _resolve_output_path(output_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    ts_arr = np.asarray(timestamps_us, dtype=np.int64)
    fnum_arr = np.asarray(frame_numbers, dtype=np.uint32)
    clean_label = str(label)

    if len(ts_arr) != len(fnum_arr) or len(ts_arr) != len(points_per_frame):
        raise ValueError(
            "timestamps_us, frame_numbers, and points_per_frame must have the same length."
        )

    normalized_frames: list[np.ndarray] = []
    counts = np.zeros(len(points_per_frame), dtype=np.uint32)
    offsets = np.zeros(len(points_per_frame) + 1, dtype=np.int64)

    running = 0
    for i, pts in enumerate(points_per_frame):
        arr = np.asarray(pts, dtype=np.float32)
        if arr.size == 0:
            arr = np.empty((0, 4), dtype=np.float32)
        else:
            arr = arr.reshape(-1, 4)
        normalized_frames.append(arr)
        counts[i] = len(arr)
        running += len(arr)
        offsets[i + 1] = running

    if running > 0:
        flat_points = np.concatenate(normalized_frames, axis=0).astype(
            np.float32, copy=False
        )
    else:
        flat_points = np.empty((0, 4), dtype=np.float32)

    saver = np.savez_compressed if compressed else np.savez
    saver(
        resolved_path,
        timestamps_us=ts_arr,
        frame_numbers=fnum_arr,
        num_points=counts,
        points=flat_points,
        point_offsets=offsets,
        label=np.array(clean_label),
    )

    return RecordingResult(
        output_path=resolved_path,
        timestamps_us=ts_arr,
        frame_numbers=fnum_arr,
        num_points=counts,
        points=flat_points,
        point_offsets=offsets,
        label=clean_label,
    )


def load_recording_npz(npz_path: str | Path) -> RecordingResult:
    """Load recorded radar frame arrays from an ``.npz`` file.

    Reads arrays with ``allow_pickle=False``.

    Args:
        npz_path: Path to the ``.npz`` recording file.

    Returns:
        Reconstructed :class:`RecordingResult`.
    """
    path = Path(npz_path)

    with np.load(path, allow_pickle=False) as data:
        timestamps_us = np.asarray(data["timestamps_us"], dtype=np.int64)
        frame_numbers = np.asarray(data["frame_numbers"], dtype=np.uint32)
        num_points = np.asarray(data["num_points"], dtype=np.uint32)
        points = np.asarray(data["points"], dtype=np.float32)
        point_offsets = np.asarray(data["point_offsets"], dtype=np.int64)
        label = str(data["label"].item())

    return RecordingResult(
        output_path=path,
        timestamps_us=timestamps_us,
        frame_numbers=frame_numbers,
        num_points=num_points,
        points=points,
        point_offsets=point_offsets,
        label=label,
    )
