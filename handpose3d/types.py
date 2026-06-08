"""Core data types and MediaPipe-21 landmark indices.

Coordinate convention: OpenCV camera frame, camera 0 = world origin,
+X right, +Y down, +Z forward. Units: millimetres.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

NUM_LANDMARKS = 21

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20


@dataclass
class HandLandmarks2D:
    """21 landmarks in pixel coordinates, MediaPipe order."""

    points: npt.NDArray[np.float64]  # (21, 2) pixels
    handedness: str
    score: float
    timestamp_ns: int

    def __repr__(self) -> str:
        return (
            f"HandLandmarks2D({self.handedness}, score={self.score:.2f}, "
            f"21x2 px, t={self.timestamp_ns})"
        )


@dataclass
class HandLandmarks3D:
    """21 landmarks in mm, camera-0 frame, MediaPipe order."""

    points: npt.NDArray[np.float64]  # (21, 3) mm
    handedness: str
    timestamp_ns: int

    @property
    def wrist(self) -> npt.NDArray[np.float64]:
        return np.asarray(self.points[WRIST], dtype=np.float64)

    @property
    def index_mcp(self) -> npt.NDArray[np.float64]:
        return np.asarray(self.points[INDEX_MCP], dtype=np.float64)

    @property
    def index_tip(self) -> npt.NDArray[np.float64]:
        return np.asarray(self.points[INDEX_TIP], dtype=np.float64)

    @property
    def thumb_tip(self) -> npt.NDArray[np.float64]:
        return np.asarray(self.points[THUMB_TIP], dtype=np.float64)

    @property
    def middle_tip(self) -> npt.NDArray[np.float64]:
        return np.asarray(self.points[MIDDLE_TIP], dtype=np.float64)

    @property
    def ring_tip(self) -> npt.NDArray[np.float64]:
        return np.asarray(self.points[RING_TIP], dtype=np.float64)

    @property
    def pinky_tip(self) -> npt.NDArray[np.float64]:
        return np.asarray(self.points[PINKY_TIP], dtype=np.float64)

    @property
    def fingertips(self) -> npt.NDArray[np.float64]:
        """(5, 3) array of [thumb, index, middle, ring, pinky] tips."""
        idx = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
        return np.asarray(self.points[idx], dtype=np.float64)

    def landmark(self, i: int) -> npt.NDArray[np.float64]:
        """Single landmark ``i`` as a ``(3,)`` array."""
        return np.asarray(self.points[i], dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """JSON-able dict: handedness, timestamp, all points, named key joints."""
        return {
            "handedness": self.handedness,
            "timestamp_ns": self.timestamp_ns,
            "points": np.asarray(self.points, dtype=np.float64).tolist(),
            "wrist": self.wrist.tolist(),
            "thumb_tip": self.thumb_tip.tolist(),
            "index_tip": self.index_tip.tolist(),
            "middle_tip": self.middle_tip.tolist(),
            "ring_tip": self.ring_tip.tolist(),
            "pinky_tip": self.pinky_tip.tolist(),
        }

    def __repr__(self) -> str:
        x, y, z = (float(c) for c in self.wrist)
        return (
            f"HandLandmarks3D({self.handedness}, "
            f"wrist=({x:.1f}, {y:.1f}, {z:.1f}) mm, t={self.timestamp_ns})"
        )


@dataclass
class PointingRay:
    origin: npt.NDArray[np.float64]  # (3,) mm
    direction: npt.NDArray[np.float64]  # (3,) unit vector

    def point_at(self, t: float) -> npt.NDArray[np.float64]:
        return self.origin + t * self.direction

    def to_dict(self) -> dict[str, Any]:
        return {
            "origin": np.asarray(self.origin, dtype=np.float64).tolist(),
            "direction": np.asarray(self.direction, dtype=np.float64).tolist(),
        }

    def __repr__(self) -> str:
        o = tuple(round(float(c), 1) for c in self.origin)
        d = tuple(round(float(c), 3) for c in self.direction)
        return f"PointingRay(origin={o} mm, direction={d})"


@dataclass
class StereoCalibration:
    K1: npt.NDArray[np.float64]
    D1: npt.NDArray[np.float64]
    K2: npt.NDArray[np.float64]
    D2: npt.NDArray[np.float64]
    R: npt.NDArray[np.float64]
    T: npt.NDArray[np.float64]  # mm
    P1: npt.NDArray[np.float64]  # 3x4
    P2: npt.NDArray[np.float64]  # 3x4
    image_size: tuple[int, int]  # (width, height)
    reprojection_error: float = 0.0
