"""Exponential moving-average smoothing for 3D landmarks."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from .types import HandLandmarks3D


class EMAFilter:
    """Per-landmark EMA. alpha in (0, 1]: higher = less smoothing."""

    def __init__(self, alpha: float = 0.5) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self._state: npt.NDArray[np.float64] | None = None

    def update(self, lm: HandLandmarks3D) -> HandLandmarks3D:
        if self._state is None:
            self._state = lm.points.copy()
        else:
            self._state = self.alpha * lm.points + (1.0 - self.alpha) * self._state
        return HandLandmarks3D(
            points=self._state.copy(), handedness=lm.handedness, timestamp_ns=lm.timestamp_ns
        )

    def reset(self) -> None:
        self._state = None
