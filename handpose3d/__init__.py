"""handpose3d — real-time 3D hand pose + pointing ray from two webcams."""

from __future__ import annotations

from .calibration import (
    CoverageTracker,
    board_object_points,
    calibrate_stereo,
    calibration_from_dict,
    calibration_to_dict,
    find_board_corners,
    load_calibration,
    measure_square_size_mm,
    save_calibration,
    scale_error,
    triangulate_board,
)
from .capture import ArrayCamera, Camera, StereoPair
from .detector import Detector, create_default_detector, download_model
from .filter import EMAFilter
from .geometry import compute_projection_matrices, triangulate, triangulate_points
from .ray import estimate_pointing_ray
from .synthetic import (
    BASE_HAND,
    ProjectionDetector,
    render_chessboard_pair,
    synthetic_board_poses,
    synthetic_calibration,
    synthetic_hand_motion,
)
from .tracker import FilterMode, HandTracker3D, RayMode
from .types import (
    NUM_LANDMARKS,
    HandLandmarks2D,
    HandLandmarks3D,
    PointingRay,
    StereoCalibration,
)

__version__ = "0.2.0"

__all__ = [
    "HandTracker3D",
    "FilterMode",
    "RayMode",
    "Camera",
    "ArrayCamera",
    "StereoPair",
    "Detector",
    "create_default_detector",
    "download_model",
    "EMAFilter",
    "triangulate",
    "triangulate_points",
    "compute_projection_matrices",
    "estimate_pointing_ray",
    "calibrate_stereo",
    "find_board_corners",
    "board_object_points",
    "triangulate_board",
    "measure_square_size_mm",
    "scale_error",
    "CoverageTracker",
    "load_calibration",
    "save_calibration",
    "calibration_to_dict",
    "calibration_from_dict",
    "HandLandmarks2D",
    "HandLandmarks3D",
    "PointingRay",
    "StereoCalibration",
    "NUM_LANDMARKS",
    "synthetic_calibration",
    "ProjectionDetector",
    "synthetic_hand_motion",
    "synthetic_board_poses",
    "render_chessboard_pair",
    "BASE_HAND",
]
