# motiontrack

Real-time **motion detection, multi-object tracking and speed estimation** built on OpenCV.
No model weights or GPU required: it learns the background of a fixed camera and tracks whatever moves.

![Annotated demo frame](docs/demo.jpg)

## Features

- **Detection:** MOG2 background subtraction with shadow rejection and morphological cleanup
- **Tracking:** Hungarian assignment (SciPy) with constant-velocity prediction, so IDs survive short occlusions and crossings
- **Speed estimation:** converts pixel motion to km/h using a metres-per-pixel calibration
- **Outputs:** annotated video with boxes, IDs, speed labels and trails; per-frame CSV; JSON summary
- **Verified:** an end-to-end test checks estimated speed against synthetic ground truth (within 15%)

## Install

```bash
git clone https://github.com/aayushsingh0648/motiontrack.git
cd motiontrack
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Quick start

```bash
motiontrack demo                       # generates a synthetic video and analyses it
motiontrack run traffic.mp4 -o out.mp4 --csv tracks.csv --mpp 0.05
```

Use `--show` for a live preview (`pip install -e ".[gui]"`; press `q` to quit).

### Calibrating `--mpp`

Measure a known real-world distance in pixels (for example a lane marking of 3 m spanning 60 px):
`mpp = 3 / 60 = 0.05`. Speeds are only as accurate as this number and a roughly side-on camera.

### Python API

```python
from motiontrack import process_video

summary = process_video("traffic.mp4", "out.mp4", meters_per_pixel=0.05, csv_path="tracks.csv")
for tid, s in summary.tracks.items():
    print(tid, s.median_kmh, s.max_kmh)
```

## How it works

```
frame -> MotionDetector (MOG2 + morphology + contours)
      -> CentroidTracker (predict, Hungarian match, spawn/retire tracks)
      -> SpeedEstimator (trail displacement * mpp / elapsed time)
      -> annotate + CSV
```

Layout: `src/motiontrack/` (detector, tracker, speed, pipeline, cli, synthetic) and `tests/`.

## Development 

```bash
pytest          # or: python -m unittest discover -s tests
ruff check .
```

CI runs both on Python 3.9 to 3.12 for every push and pull request.

## Limitations

- Assumes a **static camera**; moving cameras need stabilisation first.
- Overlapping objects merge into one blob. A learned detector (YOLO etc.) is a natural next step; the `Detection` interface is already decoupled for that.
- Speed assumes motion on a single plane; strong perspective needs a homography.

## License

MIT
