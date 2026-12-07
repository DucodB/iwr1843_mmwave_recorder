# IWR1843 mmWave Recorder

Python recorder for TI IWR1843BOOST mmwave radar. It reads the
radar's configuration and data UART ports, parses detected-point packets, and
saves the frames and acquisition metadata.

## Requirements

- TI IWR1843BOOST with compatible MSS/DSS firmware (see
  [Firmware and timestamps](#firmware-and-timestamps))
- Python 3.10 or newer
- USB connection to the radar's CFG and data UART ports
- A host clock synchronized to the same PTP time source as any devices you
  intend to compare against

Install the project and its Python dependencies from the repository root:

```powershell
pip install pyserial numpy polars pyzmq tomli
```

The dependencies are declared in `pyproject.toml`.

## Configure the radar

Edit [`radar_config.toml`](radar_config.toml) to match the serial ports shown by
your operating system. For example:

```toml
[radar]
name = "iwr1843_front"
cfg_port = "COM6"
data_port = "COM7"
cfg_baudrate = 115200
data_baudrate = 921600
profile_cfg = "indoor_4cm.cfg"
rtt_samples = 20
```

On Linux, use the appropriate serial device paths instead of `COM` port names.
`profile_cfg` points to the TI CLI profile used to configure the radar; the
provided profile is [`indoor_4cm.cfg`](indoor_4cm.cfg). Run commands from the
repository root so this relative path resolves as expected.

## Record data

Start a 10-second recording with the default configuration and output
directory:

```powershell
python record_radar.py
```

Choose a different config, output directory, or duration with the CLI options:

```powershell
python record_radar.py --config radar_config.toml --out-dir dataset/run_02 --duration 30
```

Attach an activity label to every frame in the recording's Parquet file with
`--label`:

```powershell
python record_radar.py --out-dir har_training/data/session_01 --duration 30 --label walking
```

To schedule a start at a Unix epoch time in **microseconds**, pass
`--start-us`. The value must be in the future when the recorder reaches the
start-wait step:

```powershell
python record_radar.py --start-us 1796387400000000
```

Without `--start-us`, the recorder schedules the start approximately 200 ms
after it finishes radar configuration and UART delay calibration.

By default, the recorder sends the profile commands before recording. Use
`--skip-config` if the radar is already configured and you want to restart it
without reconfiguring:

```powershell
python record_radar.py --skip-config
```


## Output

Each run writes two files under the selected output directory:

- `radar.parquet`: one row per captured radar frame:
  - `timestamp_us`: estimated Unix epoch time in microseconds for the **start
    of the radar frame**
  - `frame_number`: frame number reported by the radar
  - `num_points`: number of detected points
  - `label`: optional activity label supplied with `--label`
  - `points`: detected `(x, y, z, doppler)` values for that frame
- `metadata.json`: radar name and ports, profile, extracted chirp settings,
  scheduled and first-frame times, UART delay/startup calibration values,
  clock rates, frame count, and detected frame gaps

All points in a frame share that frame's timestamp; the recorder does not assign
separate timestamps to individual points. Missing frame numbers are reported
as dropped frames.

## Activity recognition (HAR)

The optional CNN trainer is in [`har_training/har_cnn.py`](har_training/har_cnn.py).
Install PyTorch in the Python environment used to run the trainer:

```powershell
python -m pip install torch
```

Collect multiple independent sessions for every activity, each in its own
directory. Labels are read from each Parquet file's `label` column, so the
directory names do not need to represent activities:

```text
har_training/data/
  walking_session_01/radar.parquet  # recorded with --label walking
  walking_session_02/radar.parquet  # recorded with --label walking
  sitting_session_01/radar.parquet  # recorded with --label sitting
  sitting_session_02/radar.parquet  # recorded with --label sitting
```

Train the model; the default checkpoint is `har_training/har_model.pt`:

```powershell
python har_training/har_cnn.py train
```

Override the data location or training parameters as needed:

```powershell
python har_training/har_cnn.py train --data-dir path/to/labeled_data --max-points 128 --epochs 40
```

The script makes an 80/20 train/validation split by complete recording session
(each `radar.parquet` file). It requires at least
two sessions per activity so each class can appear in both sets; with very few
sessions the per-class ratio is necessarily approximate. Each complete
recording is one training example: the point-cloud encoder processes its frames
and temporal 1D convolutions classify the sequence. Session lengths may differ;
training uses one session per batch. `timestamp_us` is not used as a model
input.

Classify a complete held-out session with a trained checkpoint:

```powershell
python har_training/har_cnn.py predict har_training/har_model.pt path/to/radar.parquet
```

The output gives one predicted activity and confidence for the session, along
with whether it matches the Parquet label. 

## Firmware and timestamps

The recorder expects the custom firmware behavior present in this repository's
`firmware` sources. In particular, compatible firmware must:

1. Put the DSP frame-start cycle count in the packet header's `timeCpuCycles`
   field.
2. Print `SYNC_START_CYCLES <count>` on the CFG UART after the first frame.
   This count measures the delay from receiving `sensorStart` to the first
   frame trigger.

The recorder uses the firmware-reported startup delay and the DSP frame-start
counter to estimate frame times. It unwraps the 32-bit DSP counter and converts
ticks using the configured 600 MHz DSP clock rate. The scheduled start and UART
round-trip calibration come from the host's system clock.

