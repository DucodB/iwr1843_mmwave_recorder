# IWR1843 mmWave Recorder

Record TI IWR1843BOOST point clouds to Parquet, with frame timestamps and activity labels. Train a CNN to recognise activities.

## Setup

- Python 3.10+
- IWR1843BOOST with the compatible firmware described below
- CFG and data UART connections

Create and enable a virtual environment:

```
python -m venv .venv && source .venv/bin/activate
```

Install dependencies:
```powershell
python -m pip install -e .
```

Set the serial ports and profile path in [`radar_config.toml`](radar_config.toml).
The sample radar profile is [`indoor_4cm.cfg`](indoor_4cm.cfg).

## Record

Record a five-second labeled session:

```powershell
python record_radar.py --out-dir dataset/session_1/run_00 --duration 5 --label clapping
```

Labels are listed in [`activities.md`](activities.md). Use a new output
directory for each run. Without `--label`, the Parquet label is empty and the
recording cannot be used for training.

Recorder options:

| Option | Default | Description |
| --- | --- | --- |
| `--config PATH` | `radar_config.toml` | TOML configuration file |
| `--out-dir PATH` | `dataset/run_01` | Directory for the Parquet and metadata files |
| `--duration SECONDS` | `10.0` | Recording duration |
| `--start-us UNIX_EPOCH_US` | unset | Optional scheduled start time in Unix-epoch microseconds |
| `--label LABEL` | unset | Activity label stored with every frame |
| `--skip-config` | off | Do not send the radar configuration over the CFG port |

Use `--skip-config` only if the radar is already configured. See every available
option in the terminal with `python record_radar.py --help`.

Each output directory contains:

- `radar.parquet`: one row per frame, with `timestamp_us`, `frame_number`,
  `num_points`, `label`, and detected `(x, y, z, doppler)` points.
- `metadata.json`: radar settings, timing information, and frame/drop counts.

### Batch activity recording

Run `python record_activites.py` to record a randomized batch. It reads labels
from `activities.md`, displays each activity before recording, and saves 20
five-second runs under `dataset/session_x/run_00` through `run_19`. It uses
`radar_config.toml`; edit `out_dir`, `duration_s`, or the loop count in the
script to change the output location or recording plan.

## Train and predict activities

Install dependencies as above, then collect several labeled sessions per
activity. The trainer reads `radar.parquet` files recursively:

```text
dataset/
  session_1/run_00/radar.parquet
  session_1/run_01/radar.parquet
  session_2/run_00/radar.parquet
```

Train on the repository's `dataset/` folder:

```powershell
python har_training\har_cnn.py train --data-dir dataset
```

The trainer uses an approximately 80/20 split per activity, keeping each
recording file wholly in either training or validation. It requires at least
two recordings per activity. The best checkpoint is saved to
`har_training/har_model.pt`.

CNN CLI options:

| Command | Argument | Default | Description |
| --- | --- | --- | --- |
| `train` | `--data-dir PATH` | `har_training/dataset` | Root directory searched recursively for `radar.parquet` files |
| `train` | `--output PATH` | `har_training/har_model.pt` | Path to save the best model checkpoint |
| `train` | `--max-points N` | `128` | Maximum points sampled per frame |
| `train` | `--epochs N` | `40` | Number of training epochs |
| `train` | `--learning-rate RATE` | `0.001` | Optimizer learning rate |
| `train` | `--seed N` | `42` | Random seed |
| `train`, `predict` | `--device DEVICE` | `auto` | Compute device: `auto`, `cpu`, or `cuda` |
| `predict` | `CHECKPOINT` | required | Path to the saved model checkpoint |
| `predict` | `RECORDING` | required | Path to the `radar.parquet` file to classify |

Classify a recording:

```powershell
python har_training\har_cnn.py predict har_training\har_model.pt dataset\session_1\run_00\radar.parquet
```

Show all trainer commands and options with
`python har_training\har_cnn.py --help`, or show options for a subcommand with
`python har_training\har_cnn.py train --help` and
`python har_training\har_cnn.py predict --help`.

## Firmware and timestamps

The recorder requires the repository's compatible MSS/DSS firmware: it must
put the DSP frame-start cycle count in `timeCpuCycles` and print
`SYNC_START_CYCLES <count>` after the first frame. The timestamp uses the
host's system clock, so the host must be synchronized to PTP for comparison
with other PTP devices.

`measure_clock_drift.py` uses the same scheduled-start alignment as the
recorder. Its CSV includes `arrival_time_us` and `estimated_timestamp_us`, both
Unix-epoch microseconds, for each frame. The estimate uses the scheduled start,
measured CFG UART delay, firmware startup delay, frame period, and DSP cycle
count with the configured DSS clock rate. `host_monotonic_ns` is retained for
drift analysis internally and is not included in the CSV.

