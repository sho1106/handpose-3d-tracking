"""Stereo calibration: detect board, calibrate, serialize (npz / json / URL)."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from .geometry import compute_projection_matrices, triangulate_points
from .types import StereoCalibration

SCHEMA = "handpose3d.stereo_calibration/2"


def board_object_points(board_size: tuple[int, int], square_mm: float) -> npt.NDArray[np.float32]:
    """(cols*rows, 3) planar chessboard corners in mm, row-major."""
    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : board_size[0], 0 : board_size[1]].T.reshape(-1, 2)
    objp *= square_mm
    return objp


def find_board_corners(
    image_bgr: npt.NDArray[np.uint8], board_size: tuple[int, int] = (9, 6), refine: bool = True
) -> tuple[bool, npt.NDArray[np.float32] | None]:
    """Detect chessboard inner corners; returns (found, (N,1,2) float32 | None)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, board_size)
    if not found:
        return False, None
    if refine:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, np.asarray(corners, dtype=np.float32)


def calibrate_stereo(
    images0: list[npt.NDArray[np.uint8]],
    images1: list[npt.NDArray[np.uint8]],
    board_size: tuple[int, int] = (9, 6),
    square_mm: float = 25.0,
) -> StereoCalibration:
    """Calibrate a stereo pair from synchronized chessboard image pairs."""
    objp = board_object_points(board_size, square_mm)

    objpoints: list[npt.NDArray[np.float32]] = []
    img0pts: list[npt.NDArray[np.float32]] = []
    img1pts: list[npt.NDArray[np.float32]] = []
    for im0, im1 in zip(images0, images1):
        f0, c0 = find_board_corners(im0, board_size)
        f1, c1 = find_board_corners(im1, board_size)
        if not (f0 and f1) or c0 is None or c1 is None:
            continue
        objpoints.append(objp)
        img0pts.append(c0)
        img1pts.append(c1)

    if len(objpoints) < 5:
        raise ValueError(f"only {len(objpoints)} valid pair(s); need >= 5")

    h, w = images0[0].shape[:2]
    size: tuple[int, int] = (int(w), int(h))
    _, K1, D1, _, _ = cv2.calibrateCamera(objpoints, img0pts, size, None, None)  # type: ignore[call-overload]
    _, K2, D2, _, _ = cv2.calibrateCamera(objpoints, img1pts, size, None, None)  # type: ignore[call-overload]
    rms, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
        objpoints, img0pts, img1pts, K1, D1, K2, D2, size, flags=cv2.CALIB_FIX_INTRINSIC
    )

    def f64(a: object) -> npt.NDArray[np.float64]:
        return np.asarray(a, dtype=np.float64)

    K1, D1, K2, D2, R, T = f64(K1), f64(D1), f64(K2), f64(D2), f64(R), f64(T)
    P1, P2 = compute_projection_matrices(K1, K2, R, T)
    return StereoCalibration(K1, D1, K2, D2, R, T, P1, P2, size, float(rms))


def calibration_to_dict(c: StereoCalibration) -> dict[str, Any]:
    """JSON-able dict (lists / floats only)."""
    return {
        "schema": SCHEMA,
        "units": "mm",
        "K1": c.K1.tolist(),
        "D1": c.D1.tolist(),
        "K2": c.K2.tolist(),
        "D2": c.D2.tolist(),
        "R": c.R.tolist(),
        "T": c.T.tolist(),
        "P1": c.P1.tolist(),
        "P2": c.P2.tolist(),
        "image_size": [int(c.image_size[0]), int(c.image_size[1])],
        "reprojection_error": float(c.reprojection_error),
    }


def calibration_from_dict(d: dict[str, Any]) -> StereoCalibration:
    def arr(k: str) -> npt.NDArray[np.float64]:
        return np.asarray(d[k], dtype=np.float64)

    s = d["image_size"]
    return StereoCalibration(
        arr("K1"),
        arr("D1"),
        arr("K2"),
        arr("D2"),
        arr("R"),
        arr("T"),
        arr("P1"),
        arr("P2"),
        (int(s[0]), int(s[1])),
        float(d.get("reprojection_error", 0.0)),
    )


def save_calibration(c: StereoCalibration, path: str | Path) -> None:
    """Save as .json (portable) or .npz (binary) by extension."""
    p = Path(path)
    if p.suffix == ".json":
        p.write_text(json.dumps(calibration_to_dict(c), indent=2), encoding="utf-8")
    else:
        np.savez(
            p,
            K1=c.K1,
            D1=c.D1,
            K2=c.K2,
            D2=c.D2,
            R=c.R,
            T=c.T,
            P1=c.P1,
            P2=c.P2,
            image_size=np.array(c.image_size),
            reprojection_error=np.array(c.reprojection_error),
        )


def load_calibration(path: str | Path) -> StereoCalibration:
    """Load from a local .json/.npz file or an http(s) JSON URL."""
    s = str(path)
    if s.startswith(("http://", "https://")):
        with urllib.request.urlopen(s) as resp:  # noqa: S310 - explicit http(s) only
            return calibration_from_dict(json.loads(resp.read().decode("utf-8")))
    p = Path(path)
    if p.suffix == ".json":
        return calibration_from_dict(json.loads(p.read_text(encoding="utf-8")))
    data = np.load(p)
    sz = data["image_size"]
    return StereoCalibration(
        np.asarray(data["K1"], dtype=np.float64),
        np.asarray(data["D1"], dtype=np.float64),
        np.asarray(data["K2"], dtype=np.float64),
        np.asarray(data["D2"], dtype=np.float64),
        np.asarray(data["R"], dtype=np.float64),
        np.asarray(data["T"], dtype=np.float64),
        np.asarray(data["P1"], dtype=np.float64),
        np.asarray(data["P2"], dtype=np.float64),
        (int(sz[0]), int(sz[1])),
        float(data["reprojection_error"]),
    )


# ── Accuracy verification ──────────────────────────────────────────────────────


def triangulate_board(
    corners0: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    corners1: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    calib: StereoCalibration,
) -> npt.NDArray[np.float64]:
    """Triangulate detected chessboard corners (both views) into 3D mm points."""
    p0 = np.asarray(corners0, dtype=np.float64).reshape(-1, 2)
    p1 = np.asarray(corners1, dtype=np.float64).reshape(-1, 2)
    u0 = cv2.undistortPoints(p0.reshape(-1, 1, 2), calib.K1, calib.D1, P=calib.K1).reshape(-1, 2)
    u1 = cv2.undistortPoints(p1.reshape(-1, 1, 2), calib.K2, calib.D2, P=calib.K2).reshape(-1, 2)
    return triangulate_points(
        calib.P1, calib.P2, np.asarray(u0, dtype=np.float64), np.asarray(u1, dtype=np.float64)
    )


def measure_square_size_mm(
    board_pts3d: npt.NDArray[np.float64], board_size: tuple[int, int]
) -> float:
    """Mean distance between adjacent triangulated corners — the *measured*
    square size. For a good calibration this equals the printed square size."""
    cols, rows = board_size
    grid = board_pts3d.reshape(rows, cols, 3)
    horiz = np.linalg.norm(grid[:, 1:] - grid[:, :-1], axis=2)
    vert = np.linalg.norm(grid[1:] - grid[:-1], axis=2)
    return float(np.concatenate([horiz.ravel(), vert.ravel()]).mean())


def scale_error(
    calib: StereoCalibration,
    corners0: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    corners1: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    board_size: tuple[int, int],
    square_mm: float,
) -> dict[str, float]:
    """Physical accuracy check: triangulate the board and compare its measured
    square size to the known ``square_mm``. Returns measured/expected mm and the
    error (mm and %). A small % error means metric output is trustworthy."""
    pts = triangulate_board(corners0, corners1, calib)
    measured = measure_square_size_mm(pts, board_size)
    return {
        "measured_mm": measured,
        "expected_mm": square_mm,
        "error_mm": measured - square_mm,
        "error_pct": (measured - square_mm) / square_mm * 100.0,
    }


# ── Capture coverage guidance ──────────────────────────────────────────────────


class CoverageTracker:
    """Tracks which regions of the image the board has occupied, so the capture
    tool can guide the user to fill gaps (the key to a low-error calibration)."""

    def __init__(self, image_size: tuple[int, int], grid: tuple[int, int] = (4, 3)) -> None:
        self.w, self.h = image_size
        self.cols, self.rows = grid
        self._seen: set[tuple[int, int]] = set()

    def add(self, center_xy: tuple[float, float]) -> None:
        c = min(int(center_xy[0] / self.w * self.cols), self.cols - 1)
        r = min(int(center_xy[1] / self.h * self.rows), self.rows - 1)
        self._seen.add((max(c, 0), max(r, 0)))

    def covered_fraction(self) -> float:
        return len(self._seen) / (self.cols * self.rows)

    def is_covered(self, col: int, row: int) -> bool:
        return (col, row) in self._seen

    def empty_cells(self) -> list[tuple[int, int]]:
        return [
            (c, r) for r in range(self.rows) for c in range(self.cols) if (c, r) not in self._seen
        ]

    def cell_rect(self, col: int, row: int) -> tuple[int, int, int, int]:
        """Pixel (x0, y0, x1, y1) of a grid cell, for drawing the coverage map."""
        x0 = int(col / self.cols * self.w)
        y0 = int(row / self.rows * self.h)
        x1 = int((col + 1) / self.cols * self.w)
        y1 = int((row + 1) / self.rows * self.h)
        return x0, y0, x1, y1
