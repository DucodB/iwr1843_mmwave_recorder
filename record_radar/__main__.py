"""Command-line entry point for ``python -m record_radar`` and ``record-radar``."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from .config import (
    create_radar_config,
    load_radar_config_from_toml,
    load_radar_profile,
)
from .recorder import record
from .storage import RecordingMetadata, RecordingResult

logger = logging.getLogger("record_radar")


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build and return the command-line argument parser for standalone recording."""
    parser = argparse.ArgumentParser(
        description="Record TI IWR1843BOOST 4D point clouds to an .npz archive"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("radar_config.toml"),
        help="TOML configuration file",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="Optional radar .cfg profile overriding the TOML config",
    )
    parser.add_argument(
        "--cfg-port", type=str, default=None, help="CLI serial port override"
    )
    parser.add_argument(
        "--data-port", type=str, default=None, help="Data serial port override"
    )
    parser.add_argument(
        "--cfg-baudrate", type=int, default=None, help="CLI baud rate override"
    )
    parser.add_argument(
        "--data-baudrate", type=int, default=None, help="Data baud rate override"
    )
    parser.add_argument(
        "--name", type=str, default=None, help="Radar unit name override"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset/run_01/radar.npz"),
        help="Output .npz file path (or existing directory)",
    )
    parser.add_argument(
        "--metadata-output",
        type=Path,
        default=None,
        help="Optional output .json metadata file path (defaults next to --output)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Recording duration in seconds",
    )
    parser.add_argument(
        "--start-us",
        type=int,
        default=None,
        help="Optional Unix epoch start timestamp in microseconds",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="",
        help="Activity label stored inside the .npz archive",
    )
    parser.add_argument(
        "--sync-interval",
        type=float,
        default=None,
        help="Seconds between periodic `sync` CLI queries (0 disables periodic)",
    )
    parser.add_argument(
        "--sync-burst-samples",
        type=int,
        default=None,
        help="Number of consecutive `sync` CLI queries per burst",
    )
    parser.add_argument(
        "--compressed",
        action="store_true",
        help="Save the output archive using zlib compression",
    )
    parser.add_argument(
        "--trim-to-window",
        action="store_true",
        help="Discard frames timestamped outside [start_us, end_us]",
    )
    return parser


def _main(
    argv: Sequence[str] | None = None,
) -> tuple[RecordingResult, RecordingMetadata]:
    """Run the radar recorder CLI and return ``(result, metadata)``.

    Args:
        argv: Optional list of CLI argument strings (defaults to ``sys.argv[1:]``).

    Returns:
        Tuple of :class:`RecordingResult` and :class:`RecordingMetadata`.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.config.exists():
        radar_config = load_radar_config_from_toml(
            args.config, load_profile=args.profile is None
        )
    else:
        radar_config = create_radar_config()

    if args.cfg_port is not None:
        radar_config.cfg_port = args.cfg_port
    if args.data_port is not None:
        radar_config.data_port = args.data_port
    if args.cfg_baudrate is not None:
        radar_config.cfg_baudrate = args.cfg_baudrate
    if args.data_baudrate is not None:
        radar_config.data_baudrate = args.data_baudrate
    if args.name is not None:
        radar_config.name = args.name
    if args.sync_interval is not None:
        radar_config.sync_interval_s = args.sync_interval
    if args.sync_burst_samples is not None:
        radar_config.sync_burst_samples = args.sync_burst_samples
    if args.trim_to_window:
        radar_config.trim_to_window = True
    if args.compressed:
        radar_config.compressed = True
    if args.profile is not None:
        load_radar_profile(args.profile, config=radar_config)

    try:
        return record(
            config=radar_config,
            output_path=args.output,
            duration_s=args.duration,
            start_us=args.start_us,
            label=args.label,
            compressed=radar_config.compressed,
            metadata_path=args.metadata_output,
        )
    except KeyboardInterrupt:
        logger.info("Recording interrupted. No data was stored. Radar sensor stopped.")
        raise SystemExit(130) from None


if __name__ == "__main__":
    _main()
