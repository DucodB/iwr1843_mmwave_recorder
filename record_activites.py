import argparse
import threading
import tkinter as tk
from pathlib import Path
from random import randint

from record_radar import load_radar_config_from_toml, now_us, record


def main():
    parser = argparse.ArgumentParser(
        description="Record multiple sessions of radar data for different activities"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("radar_config.toml"),
        help="TOML configuration file",
    )
    parser.add_argument(
        "--duration", type=float, default=5.0, help="Recording duration in seconds"
    )
    parser.add_argument(
        "--session_name", type=str, default="session_1", help="Output directory"
    )
    parser.add_argument(
        "--iterations", type=int, default=20, help="Number of iterations"
    )

    args = parser.parse_args()

    config = load_radar_config_from_toml(args.config)
    out_dir = Path("dataset") / args.session_name
    duration_s = args.duration

    # read activites from activities.md
    with open("activities.md", encoding="utf-8") as f:
        activities = [line.strip() for line in f.read().splitlines() if line.strip()]

    print(
        f"Starting recording session for {len(activities)} activities for {duration_s} seconds each. Output directory: {out_dir}"
    )

    root = tk.Tk()
    root.configure(bg="black")
    root.state("zoomed")
    root.bind("<Escape>", lambda _: root.destroy())

    text = tk.StringVar(value="Starting...")
    label = tk.Label(
        root,
        textvariable=text,
        font=("Segoe UI", 110, "bold"),
        fg="white",
        bg="black",
    )
    label.pack(expand=True)

    def run():
        for i in range(args.iterations):
            rnd = randint(0, len(activities) - 1)
            activity = activities[rnd]
            start_us = now_us() + 2_000_000

            root.after(0, text.set, activity)

            print("=================================================================")
            print(f"Recording activity: {activity}")
            print("=================================================================")

            result, metadata = record(
                config=config,
                output_path=out_dir / f"run_{i:02d}" / "radar.npz",
                duration_s=duration_s,
                start_us=start_us,
                label=activity,
            )
            print(
                f"Recorded {result.num_frames} frames for activity: {activity} "
                f"(saved {result.output_path}, {metadata.metadata_path})"
            )
        root.after(0, text.set, "Done")

    threading.Thread(target=run, daemon=True).start()
    root.mainloop()


if __name__ == "__main__":
    main()
