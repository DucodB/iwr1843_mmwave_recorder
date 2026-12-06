"""
Example entry point showing how to schedule and start a radar recording
at a specific Unix epoch timestamp (microseconds) from another Python script.
"""

from datetime import datetime, timezone
from pathlib import Path

from record_radar import load_config, now_us, record


def main():
    cfg = load_config(Path("radar_config.toml"))
    out_dir = Path("dataset/run_01")
    duration_s = 10.0

    # Option 1: Start at a relative offset in the future (e.g., 1 second from now)
    start_us = now_us() + 1_000_000

    # Option 2: Start at a specific wall-clock UTC time (uncomment to use)
    # target_dt = datetime(2026, 12, 4, 13, 30, 0, tzinfo=timezone.utc)
    # start_us = int(target_dt.timestamp() * 1_000_000)

    # Option 3: Use an exact PTP epoch timestamp received from your coordinator
    # start_us = 1796387400000000

    df = record(
        cfg=cfg,
        out_dir=out_dir,
        duration_s=duration_s,
        start_us=start_us,
        send_config=True
    )
    print(df)


if __name__ == "__main__":
    main()
