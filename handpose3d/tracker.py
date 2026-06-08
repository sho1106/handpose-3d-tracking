"""HandTracker3D — capture -> detect x2 -> triangulate -> filter -> ray.

Detection (the bottleneck: ~23 ms/camera on CPU) runs on a 2-thread pool, so the
two MediaPipe inferences overlap instead of serialising — ~22 fps -> ~44 fps on
the reference machine. Detections are always paired from the *same* captured
frame pair, so that invariant holds whether detection is serial or parallel.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from .capture import Camera, Frame, StereoPair
from .detector import Detector, create_default_detector
from .filter import EMAFilter
from .geometry import triangulate
from .ray import estimate_pointing_ray
from .types import HandLandmarks2D, HandLandmarks3D, PointingRay, StereoCalibration

FilterMode = Literal["none", "ema"]
RayMode = Literal["index", "wrist"]


class HandTracker3D:
    def __init__(
        self,
        camera0: int | str,
        camera1: int | str,
        calibration: StereoCalibration,
        filter_mode: FilterMode = "ema",
        ema_alpha: float = 0.5,
        ray_mode: RayMode = "index",
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        model_path: str | Path | None = None,
        _stereo: StereoPair | None = None,
        _det0: Detector | None = None,
        _det1: Detector | None = None,
    ) -> None:
        self._stereo = _stereo or StereoPair(
            Camera(camera0, width, height, fps), Camera(camera1, width, height, fps)
        )
        self._calib = calibration
        self._det0 = _det0 or create_default_detector(model_path=model_path)
        self._det1 = _det1 or create_default_detector(model_path=model_path)
        self._ray_mode: RayMode = ray_mode
        self._filter = EMAFilter(ema_alpha) if filter_mode == "ema" else None
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="detect")
        self._frames_processed = 0

    @property
    def skew_ns(self) -> int:
        """Inter-camera capture skew of the most recent frame pair, in ns.

        A proxy for stereo sync quality: lower is better. ``0`` before the first
        :meth:`update`."""
        return self._stereo.last_skew_ns

    @property
    def frames_processed(self) -> int:
        """Number of frame pairs processed via :meth:`update`."""
        return self._frames_processed

    def open(self) -> None:
        self._stereo.open()

    def release(self) -> None:
        self._stereo.release()
        self._det0.close()
        self._det1.close()
        self._pool.shutdown(wait=False)

    def __enter__(self) -> HandTracker3D:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.release()

    def _detect_pair(
        self, frame0: Frame, frame1: Frame, ts: int
    ) -> tuple[HandLandmarks2D, HandLandmarks2D] | None:
        """Detect one hand in each frame, both cameras in parallel."""
        f0 = self._pool.submit(self._det0.detect, frame0, ts)
        f1 = self._pool.submit(self._det1.detect, frame1, ts)
        dets0 = f0.result()
        dets1 = f1.result()
        if not dets0 or not dets1:
            return None
        return dets0[0], dets1[0]

    def update(self) -> tuple[HandLandmarks3D, PointingRay] | None:
        """Process one frame pair. Returns None when no hand is reconstructed;
        the filter is reset on loss so re-entry does not glide from stale state."""
        frame0, frame1, ts = self._stereo.read()
        self._frames_processed += 1
        pair = self._detect_pair(frame0, frame1, ts)
        if pair is None:
            self._reset_filter()
            return None

        lm3d = triangulate(pair[0], pair[1], self._calib)
        if lm3d is None:
            self._reset_filter()
            return None

        if self._filter is not None:
            lm3d = self._filter.update(lm3d)
        return lm3d, estimate_pointing_ray(lm3d, self._ray_mode)

    def _reset_filter(self) -> None:
        if self._filter is not None:
            self._filter.reset()
