from __future__ import annotations

import numpy as np

from handpose3d.capture import ArrayCamera, StereoPair
from handpose3d.tracker import HandTracker3D
from handpose3d.types import NUM_LANDMARKS, PointingRay, StereoCalibration
from tests.conftest import BASE_HAND, ProjectionDetector


def _frames(n: int) -> np.ndarray:
    return np.zeros((n, 480, 640, 3), dtype=np.uint8)


def _tracker(
    calib: StereoCalibration, fail1: bool = False, filter_mode: str = "ema"
) -> HandTracker3D:
    pose = BASE_HAND + np.array([0.0, 0.0, 500.0])
    stereo = StereoPair(ArrayCamera(_frames(20), loop=True), ArrayCamera(_frames(20), loop=True))
    det0 = ProjectionDetector(pose, calib.P1)
    det1 = ProjectionDetector(pose, calib.P2, fail=fail1)
    return HandTracker3D(
        0,
        1,
        calib,
        filter_mode=filter_mode,  # type: ignore[arg-type]
        _stereo=stereo,
        _det0=det0,
        _det1=det1,
    )


def test_update_returns_landmarks_and_ray(simple_calibration: StereoCalibration) -> None:
    with _tracker(simple_calibration) as t:
        result = t.update()
    assert result is not None
    lm, ray = result
    assert lm.points.shape == (NUM_LANDMARKS, 3)
    assert isinstance(ray, PointingRay)
    assert abs(np.linalg.norm(ray.direction) - 1.0) < 1e-6


def test_update_none_when_one_camera_fails(simple_calibration: StereoCalibration) -> None:
    with _tracker(simple_calibration, fail1=True) as t:
        for _ in range(3):
            assert t.update() is None


def test_filter_resets_after_loss(simple_calibration: StereoCalibration) -> None:
    """After a None gap the filter restarts, so output snaps (no glide)."""
    pose = BASE_HAND + np.array([0.0, 0.0, 500.0])
    far = BASE_HAND + np.array([0.0, 0.0, 900.0])
    stereo = StereoPair(ArrayCamera(_frames(10), loop=True), ArrayCamera(_frames(10), loop=True))
    d0 = ProjectionDetector(pose, simple_calibration.P1)
    d1 = ProjectionDetector(pose, simple_calibration.P2)
    t = HandTracker3D(0, 1, simple_calibration, _stereo=stereo, _det0=d0, _det1=d1)
    t.open()
    t.update()  # establish filter state near `pose`
    # simulate loss
    t._det1._fail = True  # type: ignore[attr-defined]
    assert t.update() is None
    # hand reappears far away
    t._det1._fail = False  # type: ignore[attr-defined]
    t._det0 = ProjectionDetector(far, simple_calibration.P1)  # type: ignore[assignment]
    t._det1 = ProjectionDetector(far, simple_calibration.P2)  # type: ignore[assignment]
    result = t.update()
    t.release()
    assert result is not None
    # first frame after reset must equal the fresh measurement, not a blend
    np.testing.assert_allclose(result[0].points, far, atol=1.0)


def test_filter_none_mode(simple_calibration: StereoCalibration) -> None:
    with _tracker(simple_calibration, filter_mode="none") as t:
        assert t.update() is not None
