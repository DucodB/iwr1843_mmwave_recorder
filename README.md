# IWR1843 mmWave Recorder

Record TI IWR1843BOOST 4D point clouds (`x, y, z, doppler`) as a Python library or CLI, saving frame arrays to `.npz` and metadata to a separate `.json` file.

## Setup

- Python 3.12+
- IWR1843BOOST with compatible firmware (see below)
- CFG and data UART connections

Create and enable a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:
```bash
python -m pip install -e .
```

Default serial ports and profile settings live in [`radar_config.toml`](radar_config.toml), and the sample radar profile is [`indoor_4cm.cfg`](indoor_4cm.cfg).

## Library Usage

```python
from pathlib import Path
from record_radar import (
    create_radar_config,
    load_radar_profile,
    now_us,
    record,
)

config = create_radar_config(
    cfg_port="/dev/ttyACM0",
    data_port="/dev/ttyACM1",
    cfg_baudrate=115200,
    data_baudrate=921600,
    name="iwr1843_front",
)
load_radar_profile(Path("indoor_4cm.cfg"), config=config)

result, metadata = record(
    config=config,
    output_path=Path("dataset/run_01/radar.npz"),
    duration_s=5.0,
    start_us=now_us() + 1_000_000,
    label="clapping",
)
```

Also available: `load_radar_config_from_toml()` (load `RadarConfig` from TOML), `datetime_to_us()`, `load_recording_npz()`, and `load_metadata_json()`.

## CLI Usage

```bash
python -m record_radar --output dataset/run_01/radar.npz --duration 5 --label clapping
```

You can also run `record-radar` directly after installing the package.

| Option | Default | Description |
| --- | --- | --- |
| `--config PATH` | `radar_config.toml` | TOML configuration file |
| `--profile PATH` | from TOML | Radar `.cfg` profile override |
| `--cfg-port PORT` | from TOML | CLI serial port override |
| `--data-port PORT` | from TOML | Data serial port override |
| `--cfg-baudrate RATE` | from TOML | CLI baud rate override |
| `--data-baudrate RATE` | from TOML | Data baud rate override |
| `--name NAME` | from TOML | Radar unit name override |
| `--output PATH` | `dataset/run_01/radar.npz` | Output `.npz` path (or existing directory) |
| `--metadata-output PATH` | next to `--output` | Output `.json` metadata path |
| `--duration SECONDS` | `10.0` | Recording duration in seconds |
| `--start-us US` | unset | Scheduled Unix epoch start time (µs) |
| `--label LABEL` | `""` | Label stored with the recording |
| `--sync-interval SECONDS` | `2.0` | Seconds between periodic `sync` CLI queries (`0` disables) |
| `--sync-burst-samples N` | `3` | Consecutive `sync` CLI queries per burst |
| `--compressed` | off | Compress the `.npz` archive with zlib |
| `--lead-s SECONDS` | `0.0` | Seconds to start sensor early before `--start-us` |
| `--trim-to-window` | off | Drop frames outside `[start_us, end_us]` |

## Output Format

Each run produces two files:

- `<name>.npz`: `timestamps_us` (`int64`), `frame_numbers` (`uint32`), `num_points` (`uint32`), `points` (`float32`, shape `(N_total, 4)`), `point_offsets` (`int64`, frame `i` is `points[offset[i]:offset[i+1]]`), and `label`. Loads with `np.load(path, allow_pickle=False)`.
- `<name>.json`: `RecordingMetadata` with ports, baud rates, profile path, chirp parameters, timing/sync measurements, and frame/drop counts.

### Batch activity recording

Run `python record_activites.py` to record a randomized batch. It reads labels from `activities.md`, displays each activity before recording, and saves 20 five-second runs under `dataset/session_x/run_00` through `run_19`. It uses `radar_config.toml`; edit `out_dir`, `duration_s`, or the loop count in the script to change the output location or recording plan.

## HAR Training

Install the optional training dependency with `python -m pip install -e ".[har]"`.
The CNN trainer in `har_training/har_cnn.py` reads `.npz` recording files:

```bash
python har_training/har_cnn.py train --data-dir dataset
python har_training/har_cnn.py predict har_training/har_model.pt dataset/session_1/run_00/radar.npz
```

Run `python har_training/har_cnn.py --help` for all options.

The trainer uses an approximately 80/20 split per activity, keeping each recording file wholly in either training or validation. It requires at least two recordings per activity. The best checkpoint is saved to `har_training/har_model.pt`. Training also writes separate reports for the training and validation recordings to `har_training/har_model.train.metrics.json` and `har_training/har_model.metrics.json`. Each includes accuracy, loss, per-activity precision/recall/F1/support, macro and weighted averages, and a confusion matrix (actual labels are rows; predictions are columns).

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

## Firmware and Timestamps

Requires the repository's MSS/DSS firmware, which puts the DSP frame-start cycle count in `timeCpuCycles` and prints `SYNC_START_CYCLES <count>` after the first frame. Timestamps use the host system clock, so synchronize the host to PTP when aligning with other devices.
