# handpose3d — AI Development Context

## Purpose
Real-time 3D hand pose + pointing-ray from two ordinary webcams.
21 landmarks in mm (camera-0 frame) + one pointing ray per hand, ~30 fps target.

## Status (v0.2, rebuilt 2026-06-08)
Lean core, rewritten from zero. The prior feature-rich version is archived at
`archive/v0/` (benchmarks, MHP/STB loaders, integration/coordinate helpers,
Kalman, epipolar multi-hand matching). Strategy: ship the minimal correct core,
then re-add features bottleneck-first using measured data. Mine `archive/v0/`
and `memory/` for know-how — do not blindly copy.

## Pipeline
```
StereoPair.read()  (both cameras read in parallel on a 2-thread pool)
  -> Detector.detect() x2   (MediaPipe Tasks, one instance/camera, run in parallel)
       -> triangulate()      (OpenCV DLT -> HandLandmarks3D, mm, camera-0 frame)
            -> EMAFilter      (optional)
                 -> estimate_pointing_ray()
```
Detection (the bottleneck, ~23 ms/cam CPU) runs on a 2-thread pool in
`HandTracker3D._detect_pair`: measured ~22 fps serial -> ~38 fps parallel
(640×480, MHP images). Invariant: a 3D result is only formed from detections of
the SAME captured frame pair.

## Module Map
| Path | Key API | Responsibility |
|---|---|---|
| `handpose3d/types.py` | `HandLandmarks2D/3D`, `PointingRay`, `StereoCalibration`, landmark consts | data types (points are numpy `(21,k)` arrays) |
| `handpose3d/capture.py` | `Camera`, `ArrayCamera`, `StereoPair`, `CameraLike` | capture; `Camera.source` int index OR stream URL; `StereoPair` reads both cams on a 2-thread pool (parallel, `last_skew_ns`) |
| `handpose3d/detector.py` | `HandLandmarkerDetector`, `Detector` (Protocol), `download_model`, `create_default_detector` | MediaPipe Tasks 2D detection (pixels) |
| `handpose3d/geometry.py` | `compute_projection_matrices`, `triangulate_points`, `triangulate` | DLT; rejects non-finite + implausible span |
| `handpose3d/filter.py` | `EMAFilter` | per-landmark EMA, `reset()` |
| `handpose3d/ray.py` | `estimate_pointing_ray` | index (MCP→tip) or wrist mode |
| `handpose3d/calibration.py` | `calibrate_stereo`, `find_board_corners`, `save/load_calibration`, `calibration_to/from_dict`, `triangulate_board`, `measure_square_size_mm`, `scale_error`, `CoverageTracker` | chessboard calib; json/npz/http(s) I/O; physical accuracy check (measured square mm) + capture-coverage guidance |
| `handpose3d/tracker.py` | `HandTracker3D` | orchestration; filter reset on loss |

## Key Invariants
- Camera 0 = world origin. OpenCV convention: +X right, +Y down, +Z forward. Units **mm**.
- MediaPipe 21-landmark order; constants in `types.py` (`WRIST=0`, `INDEX_TIP=8`, …).
- `P1 = K1[I|0]`, `P2 = K2[R|T]`; `T` in mm.
- This env's mediapipe (0.10.35) has **no `mediapipe.solutions`** — only `mediapipe.tasks`.
  Use `HandLandmarkerDetector`; model at `~/.cache/handpose3d/hand_landmarker.task`.
- Examples must be **ASCII-only** (Windows cp932 console crashes on non-ASCII prints).

## Conventions
- ruff: `select=[E,F,I,UP,N]`, line-length 100, `ignore=[N803,N806]` (math-notation K/D/R/T/P allowed).
- mypy strict; coerce cv2 returns with `np.asarray(..., dtype=...)`; `# type: ignore[call-overload]`
  for `cv2.calibrateCamera(..., None, None)`.
- Tests camera-free: `tests/conftest.py` provides `simple_calibration` + `ProjectionDetector`.

## Validation
Real-image E2E (MHP dataset, archived loader): finger MPJPE ~21 mm, PCK@50 ~93%
(reproduced by v0.2 core). Full notes in `memory/`.

## Adding a feature
1. Keep the core minimal; add a new small module, not a new abstraction layer.
2. Reuse validated math from `archive/v0/` (verify, don't trust).
3. Unit-test camera-free; keep `ruff/mypy` green (`handpose3d tests` scope).
4. Update this map.
