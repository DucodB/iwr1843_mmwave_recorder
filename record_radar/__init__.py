"""TI IWR1843BOOST 4D point cloud recorder library (x, y, z, doppler).

Provides dataclass-based configuration (``RadarProfile``, ``RadarConfig``,
``RecordingResult``, ``RecordingMetadata``), error type (``RadarError``), and
functions (``load_radar_profile``, ``create_radar_config``,
``load_radar_config_from_toml``, ``record``, ``load_recording_npz``,
``load_metadata_json``, ``now_us``, ``datetime_to_us``) for orchestrating
synchronized mmWave radar recordings from an external application or GUI.

Timestamps are aligned to the system Unix epoch clock (e.g., PTP-disciplined)
using firmware ``sync`` CLI anchors (600 MHz DSP TSCL counter) with automatic
fallback to UART RTT calibration + ``SYNC_START_CYCLES`` (200 MHz MSS).
Recordings are stored as ``.npz`` arrays alongside a separate ``.json`` metadata file.

Can also be executed via ``python -m record_radar`` or ``record-radar``.
"""

from .config import (
    RadarConfig,
    RadarError,
    RadarProfile,
    create_radar_config,
    load_radar_config_from_toml,
    load_radar_profile,
)
from .recorder import record
from .storage import (
    RecordingMetadata,
    RecordingResult,
    load_metadata_json,
    load_recording_npz,
)
from .sync import datetime_to_us, now_us

__all__ = [
    "RadarConfig",
    "RadarError",
    "RadarProfile",
    "RecordingMetadata",
    "RecordingResult",
    "create_radar_config",
    "datetime_to_us",
    "load_metadata_json",
    "load_radar_config_from_toml",
    "load_radar_profile",
    "load_recording_npz",
    "now_us",
    "record",
]
