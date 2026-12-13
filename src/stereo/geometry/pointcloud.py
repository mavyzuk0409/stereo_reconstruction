"""Back-project depth samples in the rectified left-camera frame."""

import numpy as np


def backproject(
    u: np.ndarray, v: np.ndarray, depth_mm: np.ndarray, K: np.ndarray
) -> np.ndarray:
    """Return XYZ in mm (+X right, +Y down, +Z forward) for a zero-skew camera."""
    return np.column_stack(
        (
            (u - K[0, 2]) * depth_mm / K[0, 0],
            (v - K[1, 2]) * depth_mm / K[1, 1],
            depth_mm,
        )
    )


def to_world(
    points_mm: np.ndarray, world_to_camera: np.ndarray, translation_mm: np.ndarray
) -> np.ndarray:
    """Invert a rigid world-to-camera transform for row-vector points."""
    return (points_mm - translation_mm) @ world_to_camera
