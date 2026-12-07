from datetime import datetime, timezone
from pathlib import Path
from random import randint

import threading
import tkinter as tk

from record_radar import load_config, now_us, record


def main():
    cfg = load_config(Path("radar_config.toml"))
    out_dir = Path("dataset/session_x/")
    duration_s = 5.0

    # read activites from activities.md
    with open("activities.md", "r") as f:
        activities = f.read().splitlines()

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
        for i in range (20):
            rnd = randint(0, len(activities) - 1)
            activity = activities[rnd]
            start_us = now_us() + 2_000_000

            root.after(0, text.set, activity)

            print("=================================================================")
            print(f"Recording activity: {activity}")
            print("=================================================================")

            df = record(
                cfg=cfg,
                out_dir=out_dir / f"run_{i:02d}",
                duration_s=duration_s,
                start_us=start_us,
                send_config=True,
                label = activity
            )
            print(f"Recorded {len(df)} samples for activity: {activity}")
        root.after(0, text.set, "Done")
    threading.Thread(target=run, daemon=True).start()
    root.mainloop()


if __name__ == "__main__":
    main()


