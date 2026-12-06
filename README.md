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
  - `points`: detected `(x, y, z, doppler)` values for that frame
- `metadata.json`: radar name and ports, profile, extracted chirp settings,
  scheduled and first-frame times, UART delay/startup calibration values,
  clock rates, frame count, and detected frame gaps

All points in a frame share that frame's timestamp; the recorder does not assign
separate timestamps to individual points. Missing frame numbers are reported
as dropped frames.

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

