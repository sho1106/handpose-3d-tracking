from __future__ import annotations

import json

import numpy as np

from handpose3d.calibration import (
    CoverageTracker,
    board_object_points,
    calibration_from_dict,
    calibration_to_dict,
    find_board_corners,
    load_calibration,
    measure_square_size_mm,
    save_calibration,
    scale_error,
    triangulate_board,
)
from handpose3d.synthetic import synthetic_calibration
from handpose3d.types import StereoCalibration
from tests.conftest import project


def _eq(a: StereoCalibration, b: StereoCalibration) -> None:
    for f in ("K1", "D1", "K2", "D2", "R", "T", "P1", "P2"):
        np.testing.assert_allclose(getattr(a, f), getattr(b, f))
    assert a.image_size == b.image_size


def test_dict_roundtrip_is_json_safe(simple_calibration: StereoCalibration) -> None:
    d = json.loads(json.dumps(calibration_to_dict(simple_calibration)))
    _eq(calibration_from_dict(d), simple_calibration)


def test_json_and_npz_roundtrip(simple_calibration: StereoCalibration, tmp_path) -> None:
    save_calibration(simple_calibration, tmp_path / "c.json")
    save_calibration(simple_calibration, tmp_path / "c.npz")
    _eq(load_calibration(tmp_path / "c.json"), simple_calibration)
    _eq(load_calibration(tmp_path / "c.npz"), simple_calibration)


def test_load_from_url(simple_calibration: StereoCalibration, monkeypatch) -> None:
    payload = json.dumps(calibration_to_dict(simple_calibration)).encode("utf-8")

    class _Resp:
        def read(self) -> bytes:
            return payload

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *_: object) -> None:
            return None

    import handpose3d.calibration as cal

    monkeypatch.setattr(cal.urllib.request, "urlopen", lambda _u: _Resp())
    _eq(load_calibration("https://cfg.example/c.json"), simple_calibration)


def test_find_board_corners_blank() -> None:
    found, corners = find_board_corners(np.zeros((480, 640, 3), np.uint8), (9, 6))
    assert found is False
    assert corners is None


def test_find_board_corners_rendered() -> None:
    cols, rows, sq, pad = 9, 6, 40, 40
    w, h = (cols + 1) * sq + 2 * pad, (rows + 1) * sq + 2 * pad
    img = np.full((h, w, 3), 255, np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                img[pad + r * sq : pad + (r + 1) * sq, pad + c * sq : pad + (c + 1) * sq] = 0
    found, corners = find_board_corners(img, (cols, rows))
    assert found is True
    assert corners is not None
    assert corners.reshape(-1, 2).shape == (cols * rows, 2)


# -- Accuracy verification (measured square size) --


def test_board_object_points_shape_and_spacing() -> None:
    objp = board_object_points((9, 6), 25.0)
    assert objp.shape == (54, 3)
    assert np.allclose(objp[:, 2], 0.0)
    # adjacent corners in a row are 25 mm apart
    assert abs(np.linalg.norm(objp[1] - objp[0]) - 25.0) < 1e-4


def test_measured_square_size_matches_known() -> None:
    calib = synthetic_calibration()
    board = board_object_points((9, 6), 25.0).astype(np.float64) + np.array([-100.0, -60.0, 500.0])
    c0 = project(calib.P1, board)
    c1 = project(calib.P2, board)
    pts = triangulate_board(c0, c1, calib)
    measured = measure_square_size_mm(pts, (9, 6))
    assert abs(measured - 25.0) < 0.01
    se = scale_error(calib, c0, c1, (9, 6), 25.0)
    assert abs(se["error_pct"]) < 0.1
    assert abs(se["measured_mm"] - 25.0) < 0.01


# -- Coverage guidance --


def test_coverage_tracker() -> None:
    ct = CoverageTracker((640, 480), grid=(4, 3))
    assert ct.covered_fraction() == 0.0
    ct.add((10.0, 10.0))
    ct.add((630.0, 470.0))
    assert ct.is_covered(0, 0)
    assert ct.is_covered(3, 2)
    assert (1, 1) in ct.empty_cells()
    for r in range(3):
        for c in range(4):
            ct.add(((c + 0.5) / 4 * 640, (r + 0.5) / 3 * 480))
    assert ct.covered_fraction() == 1.0
    assert ct.empty_cells() == []
    x0, y0, x1, y1 = ct.cell_rect(0, 0)
    assert (x0, y0, x1, y1) == (0, 0, 160, 160)
