"""
Example campaign runner loading configuration from radar_config.toml,
capturing a PTP-scheduled 30 FPS 4D Point Cloud session, and aligning
radar.parquet with csi.parquet in Polars.
"""

from pathlib import Path
import polars as pl
from iwr1843_recorder import now_us
from iwr1843_session import IWR1843Config, run_radar_session


def main():
    session_dir = Path("dataset/session_01")
    radar_cfg = IWR1843Config.from_toml(Path("radar_config.toml"))

    # Schedule start 500 ms in the future (broadcast this exact value to CSI/MoCap/Camera)
    scheduled_start_us = now_us() + 500_000

    radar_df = run_radar_session(
        session_dir=session_dir,
        config=radar_cfg,
        duration_s=10.0,
        start_epoch_us=scheduled_start_us,
    )

    print(radar_df.head())

    # Example: aligning radar frames to CSI timestamps if csi.parquet exists
    csi_path = session_dir / "csi.parquet"
    if csi_path.exists():
        csi_df = pl.read_parquet(csi_path).sort("timestamp_us")
        aligned = csi_df.join_asof(
            radar_df.sort("timestamp_us"),
            on="timestamp_us",
            strategy="nearest",
        )
        print("Aligned CSI + Radar rows:", len(aligned))


if __name__ == "__main__":
    main()
