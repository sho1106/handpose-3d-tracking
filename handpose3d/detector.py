"""MediaPipe hand detector (Tasks API).

Modern mediapipe wheels ship only ``mediapipe.tasks`` (not the legacy
``mediapipe.solutions``), so this uses the Tasks ``HandLandmarker``, which needs
a model file. Fetch it once with :func:`download_model`.
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import mediapipe as mp
import numpy as np
import numpy.typing as npt
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

from .types import HandLandmarks2D

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def default_model_path() -> Path:
    return Path.home() / ".cache" / "handpose3d" / "hand_landmarker.task"


def download_model(dest: str | Path | None = None) -> Path:
    """Download hand_landmarker.task to the cache (or ``dest``)."""
    path = Path(dest) if dest is not None else default_model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, path)  # noqa: S310 - fixed https model URL
    return path


@runtime_checkable
class Detector(Protocol):
    def detect(
        self, frame_bgr: npt.NDArray[np.uint8], ts: int | None = None
    ) -> list[HandLandmarks2D]: ...

    def close(self) -> None: ...


class HandLandmarkerDetector:
    def __init__(
        self,
        model_path: str | Path | None = None,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
    ) -> None:
        path = Path(model_path) if model_path is not None else default_model_path()
        if not path.exists():
            raise FileNotFoundError(
                f"model not found at {path}; run handpose3d.detector.download_model() "
                f"or fetch {MODEL_URL}"
            )
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=RunningMode.IMAGE,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
        )
        self._lm = HandLandmarker.create_from_options(options)

    def detect(
        self, frame_bgr: npt.NDArray[np.uint8], ts: int | None = None
    ) -> list[HandLandmarks2D]:
        if ts is None:
            ts = time.time_ns()
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not result.hand_landmarks:
            return []
        hands: list[HandLandmarks2D] = []
        for i, lms in enumerate(result.hand_landmarks):
            pts = np.array([[p.x * w, p.y * h] for p in lms], dtype=np.float64)
            handedness, score = "Unknown", 1.0
            if result.handedness and i < len(result.handedness):
                cls = result.handedness[i][0]
                handedness, score = cls.category_name, cls.score
            hands.append(
                HandLandmarks2D(points=pts, handedness=handedness, score=score, timestamp_ns=ts)
            )
        return hands

    def close(self) -> None:
        self._lm.close()

    def __enter__(self) -> HandLandmarkerDetector:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def create_default_detector(
    model_path: str | Path | None = None,
    max_num_hands: int = 1,
    min_detection_confidence: float = 0.5,
) -> Detector:
    """Return a usable detector (Tasks API)."""
    return HandLandmarkerDetector(
        model_path=model_path,
        max_num_hands=max_num_hands,
        min_detection_confidence=min_detection_confidence,
    )
