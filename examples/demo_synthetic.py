"""Zero-hardware demo: run the REAL HandTracker3D end to end, no cameras.

This injects a synthetic stereo rig into the genuine tracker:

  * an ``ArrayCamera`` of black frames stands in for each webcam,
  * two ``ProjectionDetector`` instances replace MediaPipe, projecting a known
    moving hand into each image plane,
  * the real triangulation + EMA filter + pointing-ray code does the rest.

Output is ASCII-only (Windows cp932 consoles crash on non-ASCII). Run with:

    python examples/demo_synthetic.py
    python examples/demo_synthetic.py --frames 120 --noise-px 1.0
"""

from __future__ import annotations

import argparse

import numpy as np

from handpose3d import (
    ArrayCamera,
    HandTracker3D,
    ProjectionDetector,
    StereoPair,
    synthetic_calibration,
    synthetic_hand_motion,
    triangulate,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-hardware HandTracker3D demo.")
    ap.add_argument("--frames", type=int, default=60, help="number of frames to run")
    ap.add_argument("--noise-px", type=float, default=0.0, help="2D detector noise (pixels)")
    args = ap.parse_args()

    calib = synthetic_calibration()
    motion = synthetic_hand_motion(args.frames)  # (n, 21, 3) ground-truth hands

    # Black frames; the detectors ignore pixels and project the known pose.
    black = np.zeros((args.frames, 480, 640, 3), dtype=np.uint8)
    stereo = StereoPair(ArrayCamera(black), ArrayCamera(black))

    det0 = ProjectionDetector(motion[0], calib.P1, noise_px=args.noise_px, seed=0)
    det1 = ProjectionDetector(motion[0], calib.P2, noise_px=args.noise_px, seed=1)

    tracker = HandTracker3D(
        camera0=0,
        camera1=1,
        calibration=calib,
        filter_mode="ema",
        _stereo=stereo,
        _det0=det0,
        _det1=det1,
    )

    print(f"running {args.frames} frames, noise_px={args.noise_px:.2f}")
    print("frame |        wrist xyz (mm)        |    ray dir       | MPJPE mm")
    print("-" * 70)

    err_raw: list[float] = []  # triangulation only (accuracy)
    err_filt: list[float] = []  # after EMA (adds smoothing lag on motion)
    with tracker:
        for i in range(args.frames):
            gt = motion[i]
            det0.set_pose(gt)
            det1.set_pose(gt)

            # raw triangulation accuracy, straight from the projected 2D
            raw = triangulate(det0.detect(black[0])[0], det1.detect(black[0])[0], calib)
            if raw is not None:
                err_raw.append(float(np.linalg.norm(raw.points - gt, axis=1).mean()))

            result = tracker.update()
            if result is None:
                print(f"{i:5d} | (no hand reconstructed)")
                continue

            lm, ray = result
            mpjpe = float(np.linalg.norm(lm.points - gt, axis=1).mean())
            err_filt.append(mpjpe)

            w = lm.wrist
            d = ray.direction
            if i % 10 == 0 or i == args.frames - 1:
                print(
                    f"{i:5d} | "
                    f"({w[0]:+7.1f},{w[1]:+7.1f},{w[2]:+7.1f}) | "
                    f"({d[0]:+.2f},{d[1]:+.2f},{d[2]:+.2f}) | "
                    f"{mpjpe:7.3f}"
                )

    print("-" * 70)
    if err_raw:
        print(f"frames reconstructed: {len(err_filt)}/{args.frames}")
        print(f"  triangulation MPJPE (accuracy) : {np.mean(err_raw):8.4f} mm")
        print(f"  after EMA filter (with motion) : {np.mean(err_filt):8.4f} mm")
        print(
            "note: at noise_px=0 triangulation is ~exact; the EMA number is larger only"
            " because the filter lags a moving hand (lower ema_alpha = smoother, more lag)."
        )
    else:
        print("no frames reconstructed")


if __name__ == "__main__":
    main()
