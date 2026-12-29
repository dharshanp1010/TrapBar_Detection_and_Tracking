# Trap bar tracking

Detect up to three visible trap bar sections, follow their IDs across video frames
and estimate vertical velocity. The viewer draws green lines and tracking IDs.

## Setup

From the project root, run these commands in PowerShell to create a new
environment and install the CUDA wheels before the remaining packages.

```powershell
py -3.12 -m venv .venv-tracking
.\.venv-tracking\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1+cu126 torchvision==0.29.1+cu126
.\.venv-tracking\Scripts\python.exe -m pip install -r requirements.txt
```

## Run tracking and velocity calculation

Keep the checkpoint at `models/trapbar_best.pt`. Replace the example path
with your own video. Press **Q** to stop early and save the frames processed so far.

```powershell
.\.venv-tracking\Scripts\python.exe test_tracking.py example.mp4"
```

## Source files

| File | Purpose |
| --- | --- |
| `trapbar_detector.py` | Enhance contrast, stack three grayscale frames and detect oriented sections. |
| `optical_flow.py` | Measure motion along each section. |
| `static_lines.py` | Filter stationary background lines using motion history. |
| `bar_continuity.py` | Store each track and score possible matches. |
| `path_selector.py` | Assign detections to tracks while checking relative positions. |
| `trapbar_tracker.py` | Remove duplicates, maintain IDs and recover lost tracks. |
| `bar_velocity.py` | Estimate vertical velocity from tracked sections. |

## Velocity output

`test_tracking.py` passes each frame's tracked sections to `BarVelocity`.
 it smooths the relative height and multiplies the change between frames by FPS to calculate vertical velocity.

Each run saves a new `outputs/<video>_velocity_<timestamp>.csv` with one row
per frame. It includes the time, segment, relative height in pixels, velocity
in pixels per second, observation flag and number of sections used.
Upward velocity is positive and downward velocity is negative.
The first velocity in each segment is undefined. The uncalibrated
`velocity_m_s` column stays empty of measurements (`nan`).

The terminal reports mean absolute velocity and both directional peaks
using only finite samples. 
