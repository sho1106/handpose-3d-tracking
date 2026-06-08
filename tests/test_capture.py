from __future__ import annotations

import time

import numpy as np
import pytest

from handpose3d.capture import ArrayCamera, Camera, StereoPair, _backend_for


class SlowCam:
    """A camera whose read() blocks, to test that StereoPair overlaps the two."""

    def __init__(self, delay_s: float, ts: int) -> None:
        self.delay_s = delay_s
        self._ts = ts
        self.opened = False

    def open(self) -> None:
        self.opened = True

    def read(self) -> tuple[np.ndarray, int]:
        time.sleep(self.delay_s)
        return np.zeros((4, 4, 3), np.uint8), self._ts

    def release(self) -> None:
        pass


def test_stereo_read_is_parallel() -> None:
    """Two 30 ms cameras must finish well under the 60 ms a serial read needs."""
    sp = StereoPair(SlowCam(0.03, 1000), SlowCam(0.03, 1000))
    sp.open()
    t = time.perf_counter()
    for _ in range(5):
        sp.read()
    per = (time.perf_counter() - t) / 5
    sp.release()
    assert per < 0.05, f"{per * 1000:.1f} ms/pair — not parallel (serial ~60 ms)"


def test_stereo_open_opens_both() -> None:
    c0, c1 = SlowCam(0.0, 0), SlowCam(0.0, 0)
    sp = StereoPair(c0, c1)
    sp.open()
    sp.release()
    assert c0.opened and c1.opened


def test_stereo_skew_tracks_timestamp_gap() -> None:
    sp = StereoPair(SlowCam(0.0, 1_000_000), SlowCam(0.0, 1_500_000))
    sp.open()
    _, _, ts = sp.read()
    sp.release()
    assert sp.last_skew_ns == 500_000
    assert ts == 1_250_000


def test_stereo_no_deadlock_many_reads() -> None:
    frames = np.zeros((3, 4, 4, 3), np.uint8)
    sp = StereoPair(ArrayCamera(frames, loop=True), ArrayCamera(frames, loop=True))
    sp.open()
    for _ in range(50):
        f0, f1, _ = sp.read()
        assert f0.shape == f1.shape == (4, 4, 3)
    sp.release()


def test_array_camera_exhaustion_and_loop() -> None:
    cam = ArrayCamera(np.zeros((2, 4, 4, 3), np.uint8), loop=False)
    cam.open()
    cam.read()
    cam.read()
    with pytest.raises(StopIteration):
        cam.read()
    looped = ArrayCamera(np.zeros((2, 4, 4, 3), np.uint8), loop=True)
    looped.open()
    for _ in range(5):
        looped.read()


def test_camera_source_and_backend() -> None:
    import cv2

    assert Camera(0).source == 0
    assert Camera("rtsp://h/s").source == "rtsp://h/s"
    assert _backend_for("rtsp://h/s") == cv2.CAP_ANY
    assert isinstance(_backend_for(0), int)
