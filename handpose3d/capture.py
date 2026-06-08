"""Camera capture: local USB or network stream, plus near-simultaneous stereo."""

from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

import cv2
import numpy as np
import numpy.typing as npt

Frame = npt.NDArray[np.uint8]


class CameraLike(Protocol):
    def open(self) -> None: ...
    def read(self) -> tuple[Frame, int]: ...
    def release(self) -> None: ...


def _backend_for(source: int | str) -> int:
    if isinstance(source, str):
        return cv2.CAP_ANY  # RTSP/HTTP/file: let OpenCV/FFmpeg choose
    return cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


class Camera:
    """OpenCV camera. ``source`` is a device index (int) or a stream URL (str)."""

    def __init__(
        self, source: int | str, width: int = 640, height: int = 480, fps: int = 30
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        self._cap = cv2.VideoCapture(self.source, _backend_for(self.source))
        if not isinstance(self.source, str):
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open camera {self.source!r}")

    def read(self) -> tuple[Frame, int]:
        if self._cap is None:
            raise RuntimeError("camera not opened")
        ok, frame = self._cap.read()
        ts = time.time_ns()
        if not ok or frame is None:
            raise RuntimeError(f"read failed: {self.source!r}")
        return np.asarray(frame, dtype=np.uint8), ts

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> Camera:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


class ArrayCamera:
    """In-memory camera over a stack of frames — for tests and replay."""

    def __init__(self, frames: npt.NDArray[np.uint8], loop: bool = False) -> None:
        self._frames = frames
        self._loop = loop
        self._i = 0

    def open(self) -> None:
        self._i = 0

    def read(self) -> tuple[Frame, int]:
        if self._i >= len(self._frames):
            if not self._loop:
                raise StopIteration("no more frames")
            self._i = 0
        frame = self._frames[self._i]
        self._i += 1
        return np.asarray(frame, dtype=np.uint8), time.time_ns()

    def release(self) -> None:
        pass

    def __enter__(self) -> ArrayCamera:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


class StereoPair:
    """Two cameras captured in parallel.

    Each camera's ``read()`` runs on its own worker thread so the two blocking
    grabs overlap instead of running back-to-back. OpenCV releases the GIL during
    capture, so this genuinely halves capture latency and minimises inter-camera
    skew (``last_skew_ns``). Each camera owns a separate VideoCapture, so the
    concurrent reads are independent and safe.
    """

    def __init__(self, cam0: CameraLike, cam1: CameraLike) -> None:
        self.cam0 = cam0
        self.cam1 = cam1
        self.last_skew_ns = 0
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="stereo")

    def open(self) -> None:
        # Open in parallel too — device init can take hundreds of ms.
        f0 = self._pool.submit(self.cam0.open)
        f1 = self._pool.submit(self.cam1.open)
        f0.result()
        f1.result()

    def read(self) -> tuple[Frame, Frame, int]:
        f0 = self._pool.submit(self.cam0.read)
        f1 = self._pool.submit(self.cam1.read)
        frame0, ts0 = f0.result()
        frame1, ts1 = f1.result()
        self.last_skew_ns = abs(ts1 - ts0)
        return frame0, frame1, (ts0 + ts1) // 2

    def release(self) -> None:
        self.cam0.release()
        self.cam1.release()
        self._pool.shutdown(wait=False)

    def __enter__(self) -> StereoPair:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.release()
