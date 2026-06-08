"""Guided stereo calibration with live coverage guidance and accuracy check.

Designed for a good first-time result:

  CAPTURE mode
    - live chessboard detection in BOTH cameras (green border = usable)
    - a COVERAGE MAP shows where the board has been seen; fill the red cells
      (corners, center, near/far, tilted) for a low-error calibration
    - SPACE captures only when the board is seen in both views; u undoes

  VERIFY mode (after 'c' calibrates)
    - hold the board up and read the MEASURED square size in mm vs the printed
      size: a small % error means your metric output is trustworthy
    - press 'c' to capture MORE pairs and re-calibrate to improve accuracy

Output is ASCII-only (Windows cp932 consoles crash on non-ASCII).

Usage:
    python examples/calibration_capture.py --cam0 0 --cam1 1 --out calibration.json
    python examples/calibration_capture.py --cam0 0 --cam1 1 --board-cols 9 \
        --board-rows 6 --square-mm 25 --min-pairs 20

Keys:  SPACE capture   u undo   c calibrate/recalibrate   s save   q quit
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from handpose3d.calibration import (
    CoverageTracker,
    calibrate_stereo,
    find_board_corners,
    save_calibration,
    scale_error,
)
from handpose3d.capture import Camera, StereoPair
from handpose3d.types import StereoCalibration

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_GREEN = (0, 200, 0)
_RED = (40, 40, 220)
_YELLOW = (40, 200, 220)
_GREY = (90, 90, 90)
_WHITE = (240, 240, 240)


def _source(v: str) -> int | str:
    return int(v) if v.isdigit() else v


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cam0", type=_source, default=0)
    ap.add_argument("--cam1", type=_source, default=1)
    ap.add_argument("--board-cols", type=int, default=9)
    ap.add_argument("--board-rows", type=int, default=6)
    ap.add_argument("--square-mm", type=float, default=25.0)
    ap.add_argument("--min-pairs", type=int, default=15)
    ap.add_argument("--rms-threshold", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=Path("calibration.json"))
    return ap.parse_args()


def _draw_board(
    frame: np.ndarray, found: bool, corners: np.ndarray | None, board: tuple[int, int], label: str
) -> np.ndarray:
    view = frame.copy()
    if found and corners is not None:
        cv2.drawChessboardCorners(view, board, corners, True)
    col = _GREEN if found else _RED
    cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), col, 3)
    cv2.putText(view, f"{label}: {'OK' if found else 'no board'}", (10, 28), _FONT, 0.7, col, 2)
    return view


def _draw_coverage(view: np.ndarray, cov: CoverageTracker) -> None:
    """Overlay the coverage grid: green = captured there, red = still needed."""
    overlay = view.copy()
    for r in range(cov.rows):
        for c in range(cov.cols):
            x0, y0, x1, y1 = cov.cell_rect(c, r)
            col = _GREEN if cov.is_covered(c, r) else _RED
            cv2.rectangle(overlay, (x0, y0), (x1, y1), col, -1)
            cv2.rectangle(view, (x0, y0), (x1, y1), _GREY, 1)
    cv2.addWeighted(overlay, 0.18, view, 0.82, 0, view)


def _board_center(corners: np.ndarray) -> tuple[float, float]:
    c = corners.reshape(-1, 2).mean(axis=0)
    return float(c[0]), float(c[1])


def main() -> None:
    args = parse_args()
    board = (args.board_cols, args.board_rows)
    imgs0: list[np.ndarray] = []
    imgs1: list[np.ndarray] = []
    cov: CoverageTracker | None = None
    calib: StereoCalibration | None = None
    mode = "capture"  # or "verify"

    with StereoPair(Camera(args.cam0), Camera(args.cam1)) as stereo:
        print(f"CAPTURE: collect >= {args.min_pairs} pairs, fill the coverage map.")
        print("SPACE capture  u undo  c calibrate  s save  q quit")
        while True:
            f0, f1, _ = stereo.read()
            if cov is None:
                cov = CoverageTracker((f0.shape[1], f0.shape[0]))
            d0, c0 = find_board_corners(f0, board, refine=(mode == "verify"))
            d1, c1 = find_board_corners(f1, board, refine=(mode == "verify"))
            both = d0 and d1

            left = _draw_board(f0, d0, c0, board, "L")
            right = _draw_board(f1, d1, c1, board, "R")

            if mode == "capture":
                _draw_coverage(left, cov)
                pct = int(cov.covered_fraction() * 100)
                msg = "READY - SPACE" if both else "show board in BOTH views"
                cv2.putText(
                    left,
                    f"pairs {len(imgs0)}/{args.min_pairs}  coverage {pct}%",
                    (10, left.shape[0] - 15),
                    _FONT,
                    0.6,
                    _WHITE,
                    2,
                )
                cv2.putText(
                    right,
                    msg,
                    (10, right.shape[0] - 15),
                    _FONT,
                    0.6,
                    _GREEN if both else _YELLOW,
                    2,
                )
            else:  # verify
                if both and calib is not None and c0 is not None and c1 is not None:
                    se = scale_error(calib, c0, c1, board, args.square_mm)
                    e = se["error_pct"]
                    col = _GREEN if abs(e) < 2 else (_YELLOW if abs(e) < 5 else _RED)
                    cv2.putText(
                        left, f"measured {se['measured_mm']:.1f} mm", (10, 64), _FONT, 0.9, col, 2
                    )
                    cv2.putText(
                        left,
                        f"target {args.square_mm:.1f} mm  err {e:+.1f}%",
                        (10, 96),
                        _FONT,
                        0.7,
                        col,
                        2,
                    )
                else:
                    cv2.putText(left, "hold board in BOTH views", (10, 64), _FONT, 0.7, _YELLOW, 2)
                cv2.putText(
                    right,
                    "VERIFY  c=capture more  s=save  q=quit",
                    (10, right.shape[0] - 15),
                    _FONT,
                    0.6,
                    _WHITE,
                    2,
                )

            cv2.imshow("stereo calibration   L | R", np.hstack([left, right]))
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key == ord(" ") and mode == "capture":
                if both and c0 is not None:
                    imgs0.append(f0.copy())
                    imgs1.append(f1.copy())
                    cov.add(_board_center(c0))
                    print(
                        f"  captured {len(imgs0)}  (coverage {int(cov.covered_fraction() * 100)}%)"
                    )
                else:
                    print("  ignored - board not in both views")
            elif key == ord("u") and mode == "capture" and imgs0:
                imgs0.pop()
                imgs1.pop()
                print(f"  undo -> {len(imgs0)} pairs")
            elif key == ord("c"):
                if len(imgs0) < args.min_pairs:
                    print(f"  need {args.min_pairs} pairs, have {len(imgs0)}")
                    continue
                calib = calibrate_stereo(imgs0, imgs1, board, args.square_mm)
                rms = calib.reprojection_error
                flag = "" if rms <= args.rms_threshold else "  (HIGH - capture more varied poses)"
                print(f"  calibrated on {len(imgs0)} pairs  RMS {rms:.3f} px{flag}")
                print("  VERIFY mode: hold the board up to read measured square size.")
                mode = "verify"
            elif key == ord("s") and calib is not None:
                save_calibration(calib, args.out)
                print(f"  saved -> {args.out}")

    cv2.destroyAllWindows()
    if calib is not None:
        save_calibration(calib, args.out)
        print(f"saved -> {args.out}  (RMS {calib.reprojection_error:.3f} px)")
    else:
        print("no calibration produced")


if __name__ == "__main__":
    main()
