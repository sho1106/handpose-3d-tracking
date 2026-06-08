"""Pointing ray from a 3D hand."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from .types import HandLandmarks3D, PointingRay

_FALLBACK = np.array([0.0, 0.0, 1.0])


def _unit(v: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else _FALLBACK.copy()


def estimate_pointing_ray(lm: HandLandmarks3D, mode: str = "index") -> PointingRay:
    """Ray along the extended index finger (``index``: MCP->TIP) or from the
    wrist (``wrist``: wrist->index TIP, coarser but steadier)."""
    tip = lm.index_tip
    origin = lm.wrist if mode == "wrist" else lm.index_mcp
    return PointingRay(origin=origin.copy(), direction=_unit(tip - origin))
