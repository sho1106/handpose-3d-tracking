"""Tests for the zero-hardware synthetic helpers."""

from __future__ import annotations

import numpy as np

from handpose3d import (
    ArrayCamera,
    HandTracker3D,
    ProjectionDetector,
    StereoPair,
    synthetic_calibration,
    synthetic_hand_motion,
)
from handpose3d.geometry import triangulate
from handpose3d.synthetic import BASE_HAND


def test_synthetic_calibration_roundtrip_noiseless() -> None:
    """ProjectionDetector -> triangulate recovers a known hand exactly."""
    calib = synthetic_calibration()
    pose = BASE_HAND + np.array([10.0, -5.0, 500.0])

    det0 = ProjectionDetector(pose, calib.P1)
    det1 = ProjectionDetector(pose, calib.P2)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    lm0 = det0.detect(frame, ts=1)[0]
    lm1 = det1.detect(frame, ts=1)[0]
    lm3d = triangulate(lm0, lm1, calib, undistort=False)

    assert lm3d is not None
    assert np.allclose(lm3d.points, pose, atol=1e-6)


def test_synthetic_calibration_custom_params() -> None:
    calib = synthetic_calibration(fx=800.0, baseline_mm=200.0, image_size=(1280, 720))
    assert calib.K1[0, 0] == 800.0
    assert calib.K1[0, 2] == 640.0  # cx = width / 2
    assert calib.K1[1, 2] == 360.0  # cy = height / 2
    assert calib.T[0] == -200.0
    assert calib.image_size == (1280, 720)


def test_projection_detector_fail_returns_empty() -> None:
    calib = synthetic_calibration()
    det = ProjectionDetector(BASE_HAND, calib.P1, fail=True)
    assert det.detect(np.zeros((480, 640, 3), dtype=np.uint8)) == []


def test_projection_detector_noise_perturbs_points() -> None:
    calib = synthetic_calibration()
    pose = BASE_HAND + np.array([0.0, 0.0, 500.0])  # in front of the camera
    clean = ProjectionDetector(pose, calib.P1)
    noisy = ProjectionDetector(pose, calib.P1, noise_px=1.0, seed=0)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    p_clean = clean.detect(frame)[0].points
    p_noisy = noisy.detect(frame)[0].points
    assert not np.allclose(p_clean, p_noisy)
    # Noise is small: within a few pixels.
    assert np.linalg.norm(p_clean - p_noisy, axis=1).max() < 10.0


def test_synthetic_hand_motion_shape_and_continuity() -> None:
    n = 60
    motion = synthetic_hand_motion(n)
    assert motion.shape == (n, 21, 3)
    assert np.isfinite(motion).all()

    # Consecutive frames must be continuous (no teleporting): per-landmark
    # displacement between adjacent frames stays small.
    steps = np.linalg.norm(np.diff(motion, axis=0), axis=2)  # (n-1, 21)
    assert steps.max() < 15.0  # mm per frame


def test_synthetic_hand_motion_empty() -> None:
    assert synthetic_hand_motion(0).shape == (0, 21, 3)


def test_tracker_end_to_end_finite_landmarks() -> None:
    """The demo's core: inject synthetic rig into the real HandTracker3D."""
    calib = synthetic_calibration()
    n = 30
    motion = synthetic_hand_motion(n)
    black = np.zeros((n, 480, 640, 3), dtype=np.uint8)
    stereo = StereoPair(ArrayCamera(black), ArrayCamera(black))

    det0 = ProjectionDetector(motion[0], calib.P1)
    det1 = ProjectionDetector(motion[0], calib.P2)
    tracker = HandTracker3D(
        camera0=0,
        camera1=1,
        calibration=calib,
        filter_mode="ema",
        _stereo=stereo,
        _det0=det0,
        _det1=det1,
    )

    errors: list[float] = []
    with tracker:
        for i in range(n):
            det0.set_pose(motion[i])
            det1.set_pose(motion[i])
            result = tracker.update()
            assert result is not None
            lm, ray = result
            assert np.isfinite(lm.points).all()
            assert np.isfinite(ray.direction).all()
            assert abs(float(np.linalg.norm(ray.direction)) - 1.0) < 1e-6
            errors.append(float(np.linalg.norm(lm.points - motion[i], axis=1).mean()))

    # EMA lags a moving target, so allow a modest steady-state error; the
    # underlying triangulation is exact (verified in the roundtrip test).
    assert np.mean(errors) < 50.0
