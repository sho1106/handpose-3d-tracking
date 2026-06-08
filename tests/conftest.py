"""Shared fixtures: synthetic calibration and a camera-free projection detector.

These re-export the shipped helpers from :mod:`handpose3d.synthetic` so tests
exercise the same code paths the public API ships. The names ``BASE_HAND``,
``project``, and ``ProjectionDetector`` are kept module-level here because
other test files import them from ``conftest``.
"""

from __future__ import annotations

import pytest

from handpose3d.synthetic import (
    BASE_HAND,
    ProjectionDetector,
    project,
    synthetic_calibration,
)
from handpose3d.types import StereoCalibration

__all__ = ["BASE_HAND", "ProjectionDetector", "project", "simple_calibration"]


@pytest.fixture
def simple_calibration() -> StereoCalibration:
    return synthetic_calibration(fx=600.0, baseline_mm=120.0, image_size=(640, 480))
