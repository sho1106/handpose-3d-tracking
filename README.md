# handpose-3d-tracking

**Metric millimetre 3D hand pose + pointing ray from ~$20 of webcams.**

[![CI](https://github.com/sho1106/handpose-3d-tracking/actions/workflows/ci.yml/badge.svg)](https://github.com/sho1106/handpose-3d-tracking/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10–3.12](https://img.shields.io/badge/python-3.10--3.12-blue.svg)](https://www.python.org/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://img.shields.io/badge/mypy-checked-2a6db2.svg)](https://mypy-lang.org/)

Two ordinary USB (or network) cameras → 21 hand landmarks in **millimetres**
(camera-0 frame) plus a **pointing ray**, at **~38 fps** end-to-end on CPU.
No depth sensor, no proprietary hardware.

```
wrist ( +12.3,  -45.1, +523.0) mm   ray (+0.021, -0.154, +0.988)
```

## Why this?

You want real metric 3D — where the hand actually is in space, in mm — not just
pixels. The usual options each cost you something:

| Approach | Metric 3D? | Hardware | Notes |
|---|---|---|---|
| Single-cam MediaPipe | ✗ 2D + relative depth | 1 webcam | No true scale; depth is normalized, not millimetres |
| **handpose-3d-tracking** | **✓ mm** | **2 webcams (~$20)** | Stereo triangulation; open source, MIT |
| RealSense / Kinect | ✓ mm | depth camera | Extra cost, driver/SDK lock-in, limited platforms |
| Leap Motion | ✓ mm | proprietary device | Closed SDK, fixed sensor FOV and mounting |

The trade-off is a one-time **stereo calibration** step. In return you get
metric coordinates from commodity cameras you may already own, with a pure-Python
stack you can read and extend.

## Try it now (no camera)

No hardware? Run the synthetic demo — it projects a known 3D hand into two
virtual cameras, triangulates it back, and prints the recovered landmarks + ray:

```bash
pip install -e .
python examples/demo_synthetic.py
```

This exercises the full triangulation → filter → ray path with zero hardware,
so you can sanity-check the math before touching a webcam.

## Pipeline

```
StereoPair.read()      two cameras captured in parallel (one thread each)
  -> Detector.detect() x2   MediaPipe Tasks HandLandmarker, one per camera
       -> triangulate()      OpenCV DLT -> 21 x 3D (mm, camera-0 frame)
            -> EMAFilter      optional temporal smoothing
                 -> estimate_pointing_ray()
```

## Install

```bash
pip install -e .
python -c "import handpose3d; handpose3d.download_model()"   # ~8 MB, once
```

The installed mediapipe exposes only the Tasks API, so a model file is fetched
to `~/.cache/handpose3d/hand_landmarker.task`.

## Quick start (with cameras)

```bash
# 1. calibrate (guided: live coverage map + accuracy verification)
python examples/calibration_capture.py --cam0 0 --cam1 1 --out calibration.json
# 2. track
python examples/basic_tracking.py --calib calibration.json --cam0 0 --cam1 1
```

The calibration tool is built for a good first result: a **coverage map** turns
green where the board has been seen (fill the red cells — corners, center,
near/far, tilted), captures are gated to frames the board appears in **both**
views, and after calibrating it enters a **verify mode** that shows the
**measured square size in mm** vs the printed size (e.g. `measured 24.8 mm,
err -0.8%`) — hold the board up to read your real metric accuracy, and press
`c` to capture more and re-calibrate until the error is small.

```python
from handpose3d import HandTracker3D, load_calibration

calib = load_calibration("calibration.json")          # file path or http(s) URL
with HandTracker3D(0, 1, calib, filter_mode="ema") as tracker:
    while True:
        result = tracker.update()                      # (HandLandmarks3D, PointingRay) | None
        if result:
            lm, ray = result
            print(lm.wrist, ray.direction)             # numpy arrays, mm / unit
```

Cameras accept a device index **or** a stream URL (`Camera("rtsp://…")`).
Calibration is `.json` (portable) or `.npz` (binary) by extension, and
`load_calibration` also fetches an http(s) JSON URL for remote provisioning.

### Tuning knobs

`HandTracker3D` exposes a few constructor parameters:

| Knob | Values | Default | Effect |
|---|---|---|---|
| `filter_mode` | `"ema"`, `"none"` | `"ema"` | Temporal smoothing on/off. Use `"none"` for lowest latency / raw measurements |
| `ema_alpha` | `0.0`–`1.0` | `0.5` | EMA weight on the **new** sample. Higher = more responsive, lower = smoother |
| `ray_mode` | `"index"`, `"wrist"` | `"index"` | `index`: MCP→TIP (precise, jittier). `wrist`: wrist→index TIP (coarser, steadier) |

## Module map

| File | Responsibility |
|---|---|
| `types.py` | data types + MediaPipe-21 landmark indices |
| `capture.py` | `Camera` (int/URL), `ArrayCamera` (tests), `StereoPair` (parallel 2-thread capture) |
| `detector.py` | `Detector` / `HandLandmarkerDetector` (Tasks API), `download_model` |
| `geometry.py` | `compute_projection_matrices`, `triangulate_points`, `triangulate` |
| `filter.py` | `EMAFilter` |
| `ray.py` | `estimate_pointing_ray` |
| `calibration.py` | `calibrate_stereo`, board detection, json/npz/URL I/O |
| `tracker.py` | `HandTracker3D` orchestration |

## Coordinate frame

Camera 0 is the world origin, OpenCV convention, millimetres:

```
        +Z  (forward, away from camera 0)
       /
      /
     o ───── +X  (right)
     |
     |
    +Y  (down)
```

`P1 = K1[I|0]`, `P2 = K2[R|T]`. Landmarks follow the MediaPipe 21-point scheme
(`WRIST=0`, `INDEX_TIP=8`, …); index constants live in `types.py`.

## Design notes

- **Sync**: `StereoPair` reads both cameras on separate threads so the blocking
  grabs overlap (~1 frame latency instead of 2; `skew_ns` tracks residual).
  Consumer webcams can't be hardware-synced — some skew remains.
- **Detection is the bottleneck** (~23 ms/camera on CPU), so the two MediaPipe
  inferences run on a 2-thread pool in `HandTracker3D._detect_pair`. Measured
  end-to-end `update()`: ~22 fps serial → **~38 fps** parallel on the reference
  machine (CPU, 640×480). Detections are always paired from the same captured
  frame.
- **Robustness**: triangulation rejects non-finite results and anatomically
  implausible spans; the filter resets on tracking loss (no re-entry glide).

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `Cannot open camera 0` (or 1) | Index in use by another app, or no camera at that index. Close other apps; try indices 0/1/2. On Linux check `/dev/video*` |
| Both views show the **same image** | `--cam0` and `--cam1` point at the same device. Swap indices until each window shows a distinct camera |
| Calibration: `need >= 5 valid pairs` | Too few frames where the board was seen in **both** views. Move the board slowly across the shared field of view, varying angle/distance, until ≥5 pairs are captured |
| Model download fails (offline) | `download_model()` needs network once. Pre-fetch `hand_landmarker.task`, place it at `~/.cache/handpose3d/hand_landmarker.task`, or pass `model_path=` to `HandTracker3D` |
| Noisy / jumpy 3D | Lower `ema_alpha`, widen the camera baseline, or improve calibration coverage (more board poses) |

## FAQ

**Do I need identical cameras?** No — calibration estimates each camera's
intrinsics independently. Matching cameras just make mounting/exposure easier.

**What baseline (camera spacing) should I use?** Typically 80–200 mm. Wider
baselines lower triangulation error but shrink the overlapping field of view.

**Can it track two hands?** Not yet — the tracker matches the first detected
hand from each camera. See the roadmap.

**Is GPU required?** No. Numbers above are CPU. A GPU MediaPipe build would
raise the detection ceiling further.

## Roadmap

Honest momentum, measured-bottleneck first:

- [ ] Multi-hand matching across the stereo pair
- [ ] Kalman (constant-velocity) filter as an alternative to EMA
- [ ] Published accuracy benchmarks (synthetic + public dataset)
- [ ] PyPI release

## Dev

```bash
pip install -e ".[dev]"
pytest -q                    # camera-free
ruff check handpose3d tests
mypy handpose3d
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full loop and PR expectations.

## License

MIT — see [LICENSE](LICENSE).

---

⭐ **Star this repo** if metric 3D from cheap webcams is useful to you — it
helps others find the project.
