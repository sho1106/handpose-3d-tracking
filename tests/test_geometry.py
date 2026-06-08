from __future__ import annotations

import numpy as np

from handpose3d.geometry import triangulate, triangulate_points
from handpose3d.types import HandLandmarks2D, StereoCalibration
from tests.conftest import BASE_HAND, project


def test_triangulate_points_roundtrip(simple_calibration: StereoCalibration) -> None:
    gt = BASE_HAND + np.array([10.0, -20.0, 500.0])
    p0 = project(simple_calibration.P1, gt)
    p1 = project(simple_calibration.P2, gt)
    rec = triangulate_points(simple_calibration.P1, simple_calibration.P2, p0, p1)
    np.testing.assert_allclose(rec, gt, atol=1e-6)


def _lm(pts: np.ndarray) -> HandLandmarks2D:
    return HandLandmarks2D(points=pts, handedness="Right", score=1.0, timestamp_ns=0)


def test_triangulate_returns_hand(simple_calibration: StereoCalibration) -> None:
    gt = BASE_HAND + np.array([0.0, 0.0, 500.0])
    lm = triangulate(
        _lm(project(simple_calibration.P1, gt)),
        _lm(project(simple_calibration.P2, gt)),
        simple_calibration,
        undistort=False,
    )
    assert lm is not None
    assert lm.points.shape == (21, 3)
    np.testing.assert_allclose(lm.points, gt, atol=1e-6)


def test_triangulate_rejects_implausible_span(simple_calibration: StereoCalibration) -> None:
    gt = BASE_HAND + np.array([0.0, 0.0, 500.0])
    p0 = project(simple_calibration.P1, gt)
    p1 = project(simple_calibration.P2, gt)
    p0[8] += [200, 0]  # shove index tip far in one view -> flies away in 3D
    p1[8] -= [200, 0]
    assert triangulate(_lm(p0), _lm(p1), simple_calibration, undistort=False) is None


def test_triangulate_points_no_inf_on_degenerate() -> None:
    """Degenerate input must not yield inf (it becomes NaN or stays finite)."""
    p1 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float64)
    p2 = np.zeros((3, 4), dtype=np.float64)
    out = triangulate_points(p1, p2, np.array([[10.0, 20.0]]), np.array([[10.0, 20.0]]))
    assert not np.isinf(out).any()


def test_triangulate_returns_none_on_nonfinite(
    simple_calibration: StereoCalibration, monkeypatch
) -> None:
    """The public triangulate() must reject non-finite reconstructions (the
    reachable safety net), not leak NaN into the filter/ray."""
    import handpose3d.geometry as geo

    monkeypatch.setattr(geo, "triangulate_points", lambda *a, **k: np.full((21, 3), np.nan))
    gt = BASE_HAND + np.array([0.0, 0.0, 500.0])
    result = geo.triangulate(
        _lm(project(simple_calibration.P1, gt)),
        _lm(project(simple_calibration.P2, gt)),
        simple_calibration,
        undistort=False,
    )
    assert result is None
