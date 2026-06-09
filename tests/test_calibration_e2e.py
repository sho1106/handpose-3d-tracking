"""End-to-end stereo calibration on a VIRTUAL stereo camera (no hardware).

Renders a chessboard at many known poses into two analytically-defined cameras,
runs the real ``calibrate_stereo``, and checks it recovers the ground-truth rig
(intrinsics, baseline) and that the measured square size matches the printed
one. This verifies the whole multi-camera calibration path without a webcam.
"""

from __future__ import annotations

import numpy as np

from handpose3d.calibration import (
    calibrate_stereo,
    find_board_corners,
    measure_square_size_mm,
    triangulate_board,
)
from handpose3d.synthetic import (
    render_chessboard_pair,
    synthetic_board_poses,
    synthetic_calibration,
)

_BOARD = (9, 6)
_SQUARE_MM = 25.0


def _render_dataset() -> tuple[list, list, object]:
    gt = synthetic_calibration()  # fx=600, cx=320, cy=240, baseline=120 mm
    poses = synthetic_board_poses(16, rng=np.random.default_rng(0))
    imgs0, imgs1 = [], []
    for rvec, t in poses:
        i0, i1 = render_chessboard_pair(gt, _BOARD, _SQUARE_MM, rvec, t)
        f0, _ = find_board_corners(i0, _BOARD)
        f1, _ = find_board_corners(i1, _BOARD)
        if f0 and f1:
            imgs0.append(i0)
            imgs1.append(i1)
    return imgs0, imgs1, gt


def test_virtual_boards_are_detected_in_both_views() -> None:
    imgs0, imgs1, _ = _render_dataset()
    # The rendered chessboards must be detectable so calibration has data.
    assert len(imgs0) >= 10
    assert len(imgs0) == len(imgs1)


def test_stereo_calibration_recovers_ground_truth() -> None:
    imgs0, imgs1, gt = _render_dataset()
    calib = calibrate_stereo(imgs0, imgs1, _BOARD, _SQUARE_MM)

    assert calib.reprojection_error < 1.0  # px
    # baseline within 5% of the 120 mm ground truth
    assert abs(np.linalg.norm(calib.T) - 120.0) / 120.0 < 0.05
    # focal length within 5% of 600
    assert abs(calib.K1[0, 0] - 600.0) / 600.0 < 0.05
    # principal point near image centre
    assert abs(calib.K1[0, 2] - 320.0) < 20.0


def test_measured_square_matches_printed_on_virtual_rig() -> None:
    imgs0, imgs1, _ = _render_dataset()
    calib = calibrate_stereo(imgs0, imgs1, _BOARD, _SQUARE_MM)
    f0, c0 = find_board_corners(imgs0[0], _BOARD, refine=True)
    f1, c1 = find_board_corners(imgs1[0], _BOARD, refine=True)
    assert f0 and f1 and c0 is not None and c1 is not None
    pts = triangulate_board(c0, c1, calib)
    measured = measure_square_size_mm(pts, _BOARD)
    assert abs(measured - _SQUARE_MM) < 1.0  # mm
