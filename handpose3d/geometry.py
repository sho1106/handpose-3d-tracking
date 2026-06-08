"""Stereo geometry: projection matrices and DLT triangulation."""

from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt

from .types import HandLandmarks2D, HandLandmarks3D, StereoCalibration


def compute_projection_matrices(
    K1: npt.NDArray[np.float64],
    K2: npt.NDArray[np.float64],
    R: npt.NDArray[np.float64],
    T: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """P1 = K1[I|0] (camera 0 = origin), P2 = K2[R|T]."""
    P1 = K1 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K2 @ np.hstack([R, T.reshape(3, 1)])
    return P1, P2


def triangulate_points(
    P1: npt.NDArray[np.float64],
    P2: npt.NDArray[np.float64],
    pts1: npt.NDArray[np.float64],  # (N, 2)
    pts2: npt.NDArray[np.float64],  # (N, 2)
) -> npt.NDArray[np.float64]:  # (N, 3)
    """DLT triangulation. Degenerate points (w~0) become NaN, not inf."""
    pts4d = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
    w = pts4d[3]
    w = np.where(np.abs(w) < 1e-12, np.nan, w)
    return np.asarray((pts4d[:3] / w).T, dtype=np.float64)


def triangulate(
    lm0: HandLandmarks2D,
    lm1: HandLandmarks2D,
    calib: StereoCalibration,
    undistort: bool = True,
    max_hand_span_mm: float = 350.0,
) -> HandLandmarks3D | None:
    """Triangulate two 2D detections into a 3D hand.

    Returns None if the result is non-finite or implausibly large (a real hand
    spans < ~250 mm, so a reconstruction whose max radius from the centroid
    exceeds ``max_hand_span_mm`` indicates a bad correspondence).
    """
    pts0: npt.NDArray[np.float64] = lm0.points
    pts1: npt.NDArray[np.float64] = lm1.points
    if undistort:
        u0 = cv2.undistortPoints(pts0.reshape(-1, 1, 2), calib.K1, calib.D1, P=calib.K1)
        u1 = cv2.undistortPoints(pts1.reshape(-1, 1, 2), calib.K2, calib.D2, P=calib.K2)
        pts0 = np.asarray(u0, dtype=np.float64).reshape(-1, 2)
        pts1 = np.asarray(u1, dtype=np.float64).reshape(-1, 2)

    pts3d = triangulate_points(calib.P1, calib.P2, pts0, pts1)
    if not np.isfinite(pts3d).all():
        return None
    radius = np.linalg.norm(pts3d - pts3d.mean(axis=0), axis=1).max()
    if radius > max_hand_span_mm:
        return None

    return HandLandmarks3D(points=pts3d, handedness=lm0.handedness, timestamp_ns=lm0.timestamp_ns)
