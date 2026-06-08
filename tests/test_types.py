from __future__ import annotations

import json

import numpy as np

from handpose3d.capture import ArrayCamera, StereoPair
from handpose3d.tracker import HandTracker3D
from handpose3d.types import (
    INDEX_TIP,
    MIDDLE_TIP,
    PINKY_TIP,
    RING_TIP,
    THUMB_TIP,
    HandLandmarks2D,
    HandLandmarks3D,
    PointingRay,
    StereoCalibration,
)
from tests.conftest import BASE_HAND, ProjectionDetector


def _hand() -> HandLandmarks3D:
    pts = (BASE_HAND + np.array([0.0, 0.0, 500.0])).astype(np.float64)
    return HandLandmarks3D(points=pts, handedness="Right", timestamp_ns=123)


def test_repr_is_short_str_with_handedness() -> None:
    r = repr(_hand())
    assert isinstance(r, str)
    assert "Right" in r
    # Concise: not a full 21x3 dump.
    assert len(r) < 120
    assert r.count("\n") == 0


def test_landmarks2d_repr() -> None:
    lm = HandLandmarks2D(
        points=np.zeros((21, 2), dtype=np.float64),
        handedness="Left",
        score=0.9,
        timestamp_ns=7,
    )
    r = repr(lm)
    assert isinstance(r, str)
    assert "Left" in r
    assert len(r) < 120


def test_fingertips_shape_and_values() -> None:
    h = _hand()
    fts = h.fingertips
    assert fts.shape == (5, 3)
    np.testing.assert_array_equal(fts[0], h.points[THUMB_TIP])
    np.testing.assert_array_equal(fts[1], h.points[INDEX_TIP])
    np.testing.assert_array_equal(fts[2], h.points[MIDDLE_TIP])
    np.testing.assert_array_equal(fts[3], h.points[RING_TIP])
    np.testing.assert_array_equal(fts[4], h.points[PINKY_TIP])


def test_named_tip_accessors_match_points() -> None:
    h = _hand()
    np.testing.assert_array_equal(h.thumb_tip, h.points[THUMB_TIP])
    np.testing.assert_array_equal(h.index_tip, h.points[INDEX_TIP])
    np.testing.assert_array_equal(h.middle_tip, h.points[MIDDLE_TIP])
    np.testing.assert_array_equal(h.ring_tip, h.points[RING_TIP])
    np.testing.assert_array_equal(h.pinky_tip, h.points[PINKY_TIP])
    assert h.index_tip.shape == (3,)


def test_landmark_accessor() -> None:
    h = _hand()
    np.testing.assert_array_equal(h.landmark(INDEX_TIP), h.points[INDEX_TIP])
    assert h.landmark(0).shape == (3,)


def test_to_dict_is_json_dumpable_and_round_trips() -> None:
    h = _hand()
    d = h.to_dict()
    s = json.dumps(d)
    back = json.loads(s)
    assert back["handedness"] == "Right"
    assert back["timestamp_ns"] == 123
    assert len(back["points"]) == 21
    assert len(back["points"][0]) == 3
    np.testing.assert_allclose(np.array(back["points"]), h.points)
    np.testing.assert_allclose(np.array(back["index_tip"]), h.index_tip)


def test_pointing_ray_to_dict_and_repr() -> None:
    ray = PointingRay(
        origin=np.array([1.0, 2.0, 3.0]),
        direction=np.array([0.0, 0.0, 1.0]),
    )
    d = ray.to_dict()
    s = json.dumps(d)
    back = json.loads(s)
    np.testing.assert_allclose(np.array(back["origin"]), ray.origin)
    np.testing.assert_allclose(np.array(back["direction"]), ray.direction)
    r = repr(ray)
    assert isinstance(r, str)
    assert len(r) < 120


def test_tracker_skew_ns_is_int(simple_calibration: StereoCalibration) -> None:
    frames = np.zeros((20, 480, 640, 3), dtype=np.uint8)
    pose = BASE_HAND + np.array([0.0, 0.0, 500.0])
    stereo = StereoPair(ArrayCamera(frames, loop=True), ArrayCamera(frames, loop=True))
    det0 = ProjectionDetector(pose, simple_calibration.P1)
    det1 = ProjectionDetector(pose, simple_calibration.P2)
    with HandTracker3D(0, 1, simple_calibration, _stereo=stereo, _det0=det0, _det1=det1) as t:
        assert t.skew_ns == 0
        assert t.frames_processed == 0
        t.update()
        assert isinstance(t.skew_ns, int)
        assert t.skew_ns >= 0
        assert t.frames_processed == 1
