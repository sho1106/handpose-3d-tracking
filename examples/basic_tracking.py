"""Minimal 3D hand tracking: print wrist position and pointing ray.

Usage:
    python examples/basic_tracking.py --calib calibration.json --cam0 0 --cam1 1
"""

from __future__ import annotations

import argparse

from handpose3d import HandTracker3D, load_calibration


def _source(v: str) -> int | str:
    return int(v) if v.isdigit() else v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default="calibration.json")
    ap.add_argument("--cam0", type=_source, default=0)
    ap.add_argument("--cam1", type=_source, default=1)
    ap.add_argument("--filter", default="ema", choices=["none", "ema"])
    args = ap.parse_args()

    calib = load_calibration(args.calib)
    with HandTracker3D(
        args.cam0,
        args.cam1,
        calib,
        filter_mode=args.filter,  # type: ignore[arg-type]
    ) as tracker:
        print("tracking - Ctrl+C to stop")
        try:
            while True:
                result = tracker.update()
                if result is None:
                    continue
                lm, ray = result
                w = lm.wrist
                d = ray.direction
                print(
                    f"wrist ({w[0]:+7.1f}, {w[1]:+7.1f}, {w[2]:+7.1f}) mm  "
                    f"ray ({d[0]:+.3f}, {d[1]:+.3f}, {d[2]:+.3f})"
                )
        except KeyboardInterrupt:
            print("\nstopped")


if __name__ == "__main__":
    main()
