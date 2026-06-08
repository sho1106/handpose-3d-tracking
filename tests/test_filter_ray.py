from __future__ import annotations

import numpy as np
import pytest

from handpose3d.filter import EMAFilter
from handpose3d.ray import estimate_pointing_ray
from handpose3d.types import INDEX_MCP, NUM_LANDMARKS, WRIST, HandLandmarks3D


def _hand(offset: float) -> HandLandmarks3D:
    pts = np.zeros((NUM_LANDMARKS, 3), dtype=np.float64)
    pts[:, 0] = np.arange(NUM_LANDMARKS) + offset
    return HandLandmarks3D(points=pts, handedness="Right", timestamp_ns=0)


def test_ema_alpha1_passthrough() -> None:
    f = EMAFilter(alpha=1.0)
    out = f.update(_hand(10.0))
    np.testing.assert_allclose(out.points, _hand(10.0).points)


def test_ema_smooths_and_resets() -> None:
    f = EMAFilter(alpha=0.5)
    f.update(_hand(0.0))
    out = f.update(_hand(100.0))
    np.testing.assert_allclose(out.points[0, 0], 50.0, atol=0.1)
    f.reset()
    out2 = f.update(_hand(7.0))
    np.testing.assert_allclose(out2.points[0, 0], 7.0)


def test_ema_invalid_alpha() -> None:
    with pytest.raises(ValueError):
        EMAFilter(alpha=0.0)


def test_pointing_ray_unit_and_origin() -> None:
    pts = np.zeros((NUM_LANDMARKS, 3), dtype=np.float64)
    pts[INDEX_MCP] = [0, 0, 500]
    pts[8] = [0, 0, 600]  # INDEX_TIP
    pts[WRIST] = [0, 50, 480]
    lm = HandLandmarks3D(points=pts, handedness="Right", timestamp_ns=0)
    r_index = estimate_pointing_ray(lm, "index")
    assert abs(np.linalg.norm(r_index.direction) - 1.0) < 1e-9
    np.testing.assert_allclose(r_index.origin, pts[INDEX_MCP])
    r_wrist = estimate_pointing_ray(lm, "wrist")
    np.testing.assert_allclose(r_wrist.origin, pts[WRIST])
