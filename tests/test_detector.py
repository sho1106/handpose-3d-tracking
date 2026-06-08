"""Real MediaPipe detector smoke tests. Skipped if the model isn't downloaded."""

from __future__ import annotations

import numpy as np
import pytest

from handpose3d.detector import (
    HandLandmarkerDetector,
    create_default_detector,
    default_model_path,
)

pytestmark = pytest.mark.skipif(
    not default_model_path().exists(),
    reason="hand_landmarker.task not downloaded (run handpose3d.download_model())",
)


def test_detect_blank_frame_returns_empty() -> None:
    det = HandLandmarkerDetector()
    out = det.detect(np.zeros((480, 640, 3), np.uint8))
    det.close()
    assert out == []  # no hand in a blank frame, and the Tasks model loaded & ran


def test_create_default_detector_is_usable() -> None:
    det = create_default_detector()
    assert hasattr(det, "detect")
    assert hasattr(det, "close")
    det.close()
