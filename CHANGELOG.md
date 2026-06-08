# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-06

Lean rebuild of the core from scratch, bottleneck-first.

### Added
- **Parallel stereo capture** — `StereoPair` reads both cameras on separate
  threads so the blocking grabs overlap (~1 frame latency instead of 2);
  `skew_ns` exposes residual inter-camera skew.
- **Parallel detection** — the two MediaPipe Tasks `HandLandmarker` inferences
  run on a 2-thread pool, raising end-to-end `update()` from ~22 fps to ~38 fps
  on CPU (640×480, reference machine).
- **Metric triangulation** — OpenCV DLT producing 21 landmarks in millimetres
  in the camera-0 frame; rejects non-finite results and anatomically
  implausible spans.
- **Calibration I/O** — chessboard stereo calibration with `.json` (portable)
  and `.npz` (binary) round-trip, plus loading from an http(s) JSON URL for
  remote provisioning.
- **EMA filter** — optional per-landmark temporal smoothing (`ema_alpha`),
  resets on tracking loss to avoid re-entry glide.
- **Pointing ray** — `estimate_pointing_ray` with `index` (MCP→TIP) and `wrist`
  (wrist→index TIP) modes.
- **`HandTracker3D`** high-level orchestration API with `filter_mode`,
  `ema_alpha`, and `ray_mode` knobs; cameras accept a device index or stream URL.
- Camera-free test suite using synthetic calibration and landmark data.

[Unreleased]: https://github.com/sho1106/handpose-3d-tracking/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/sho1106/handpose-3d-tracking/releases/tag/v0.2.0
