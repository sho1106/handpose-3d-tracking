"""Latency of the non-detection pipeline (triangulate + filter + ray).

End-to-end fps is dominated by MediaPipe detection (hardware-dependent, not
measured here). The part this library owns must stay far inside a 30 fps budget
so it is never the bottleneck; this guards against an order-of-magnitude
regression.
"""

from __future__ import annotations

import time

import numpy as np

from handpose3d.filter import EMAFilter
from handpose3d.geometry import triangulate
from handpose3d.ray import estimate_pointing_ray
from handpose3d.types import HandLandmarks2D, StereoCalibration
from tests.conftest import BASE_HAND, project

_BUDGET_MS = 33.0


def _lm(pts: np.ndarray) -> HandLandmarks2D:
    return HandLandmarks2D(points=pts, handedness="Right", score=1.0, timestamp_ns=0)


def test_pipeline_latency_within_budget(simple_calibration: StereoCalibration) -> None:
    gt = BASE_HAND + np.array([0.0, 0.0, 500.0])
    l0 = _lm(project(simple_calibration.P1, gt))
    l1 = _lm(project(simple_calibration.P2, gt))
    filt = EMAFilter(0.5)

    def step() -> None:
        lm = triangulate(l0, l1, simple_calibration)
        assert lm is not None
        lm = filt.update(lm)
        estimate_pointing_ray(lm)

    for _ in range(5):
        step()
    n = 200
    t = time.perf_counter()
    for _ in range(n):
        step()
    ms = (time.perf_counter() - t) / n * 1000
    assert ms < _BUDGET_MS, f"{ms:.2f} ms/frame exceeds {_BUDGET_MS} ms"
