"""Zero-hardware synthetic helpers: run the full pipeline with no cameras,
no model download, and no calibration.

These are shipped (not test-only) utilities for demos, examples, and unit
tests. The core idea: build a known stereo rig analytically, project a known
3D hand into both image planes, and feed those 2D points back through the real
triangulation / tracking code. The round trip is exact in the noiseless case,
so it doubles as a self-check of the geometry.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from .geometry import compute_projection_matrices
from .types import HandLandmarks2D, StereoCalibration

# A simple open-hand shape (21, 3) in mm, wrist at origin, MediaPipe-21 order.
BASE_HAND: npt.NDArray[np.float64] = np.array(
    [
        [0, 0, 0],
        [20, -30, 0],
        [30, -42, 0],
        [35, -50, 0],
        [38, -57, 0],
        [20, 0, 0],
        [20, 22, 0],
        [20, 38, 0],
        [20, 52, 0],
        [0, 5, 0],
        [0, 27, 0],
        [0, 44, 0],
        [0, 58, 0],
        [-20, 3, 0],
        [-20, 24, 0],
        [-20, 40, 0],
        [-20, 54, 0],
        [-38, -2, 0],
        [-38, 17, 0],
        [-38, 30, 0],
        [-38, 42, 0],
    ],
    dtype=np.float64,
)


def synthetic_calibration(
    fx: float = 600.0,
    baseline_mm: float = 120.0,
    image_size: tuple[int, int] = (640, 480),
) -> StereoCalibration:
    """Build a perfect, distortion-free stereo rig.

    Both cameras share intrinsics ``K`` (focal ``fx``, principal point at the
    image centre). Camera 1 sits ``baseline_mm`` to the right of camera 0 along
    +X with identity rotation, so ``T = [-baseline, 0, 0]`` (camera-0 frame).
    """
    width, height = image_size
    cx, cy = width / 2.0, height / 2.0
    K = np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1]], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)
    R = np.eye(3, dtype=np.float64)
    T = np.array([-float(baseline_mm), 0.0, 0.0], dtype=np.float64)
    P1, P2 = compute_projection_matrices(K, K, R, T)
    return StereoCalibration(K, D, K, D, R, T, P1, P2, (width, height))


def project(P: npt.NDArray[np.float64], pts3d: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Project (N, 3) world points to (N, 2) pixels through a 3x4 matrix."""
    h = np.hstack([pts3d, np.ones((len(pts3d), 1))]) @ P.T
    return np.asarray(h[:, :2] / h[:, 2:3], dtype=np.float64)


class ProjectionDetector:
    """Camera-free, :class:`~handpose3d.detector.Detector`-compatible fake.

    Constructed from a 3D pose ``(21, 3)`` and a 3x4 projection matrix; each
    ``detect()`` returns one :class:`HandLandmarks2D` with the analytically
    projected 2D points. Optional Gaussian pixel noise (``noise_px``) models
    detector jitter; ``fail=True`` makes it return no detection (lost hand).

    The projection is recomputed on each ``detect`` call so the same instance
    can be re-pointed at a new pose via :meth:`set_pose`.
    """

    def __init__(
        self,
        pose3d: npt.NDArray[np.float64],
        P: npt.NDArray[np.float64],
        noise_px: float = 0.0,
        fail: bool = False,
        seed: int | None = None,
    ) -> None:
        self._pose = np.asarray(pose3d, dtype=np.float64)
        self._P = np.asarray(P, dtype=np.float64)
        self._noise_px = float(noise_px)
        self._fail = fail
        self._rng = np.random.default_rng(seed)

    def set_pose(self, pose3d: npt.NDArray[np.float64]) -> None:
        """Re-point this detector at a new 3D hand pose."""
        self._pose = np.asarray(pose3d, dtype=np.float64)

    def detect(
        self, frame_bgr: npt.NDArray[np.uint8], ts: int | None = None
    ) -> list[HandLandmarks2D]:
        if self._fail:
            return []
        pts = project(self._P, self._pose)
        if self._noise_px > 0.0:
            pts = pts + self._rng.normal(0.0, self._noise_px, size=pts.shape)
        return [
            HandLandmarks2D(
                points=pts,
                handedness="Right",
                score=1.0,
                timestamp_ns=ts if ts is not None else 0,
            )
        ]

    def close(self) -> None:
        pass


def synthetic_hand_motion(
    n_frames: int,
    rng: np.random.Generator | None = None,
) -> npt.NDArray[np.float64]:
    """Generate ``(n_frames, 21, 3)`` of BASE_HAND moving along a smooth path.

    The wrist traces a small circle (~40 mm radius) in the XY plane at a depth
    of ~500 mm in front of camera 0, with a gentle depth wobble. Motion is
    continuous frame-to-frame (no teleporting), which keeps the EMA filter happy.
    The ``rng`` argument is accepted for API symmetry; the path itself is
    deterministic so demos and tests are reproducible.
    """
    if n_frames <= 0:
        return np.empty((0, 21, 3), dtype=np.float64)
    _ = rng  # reserved for future jittered paths; path is deterministic for now
    radius = 40.0
    depth = 500.0
    depth_wobble = 30.0
    # Two full circles over the sequence, regardless of length.
    t = np.linspace(0.0, 4.0 * np.pi, n_frames)
    cx = radius * np.cos(t)
    cy = radius * np.sin(t)
    cz = depth + depth_wobble * np.sin(0.5 * t)
    offsets = np.stack([cx, cy, cz], axis=1)  # (n, 3)
    return np.asarray(BASE_HAND[None, :, :] + offsets[:, None, :], dtype=np.float64)
