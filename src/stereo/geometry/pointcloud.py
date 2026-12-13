"""Recover points in the rectified left camera or a specified world frame."""

import numpy as np


def backproject(
    u: np.ndarray, v: np.ndarray, depth_mm: np.ndarray, K: np.ndarray
) -> np.ndarray:
    """Invert perspective projection at the supplied axial depths.

    Parameters
    ----------
    u, v : ndarray, shape (N,)
        Column and row coordinates in the rectified left image, in pixels.
    depth_mm : ndarray, shape (N,)
        Positive Z in mm from Eq. (15.39), or NaN for invalid samples.
    K : ndarray, shape (3, 3)
        Zero-skew rectified intrinsics with focal lengths and principal point in px.

    Returns
    -------
    ndarray, shape (N, 3), dtype float64
        XYZ in mm, with X right, Y down and Z forward. NaN depths give NaN rows.

    Raises
    ------
    ValueError
        If the sample vectors differ in shape or the focal lengths are invalid.
    """
    if u.ndim != 1 or u.shape != v.shape or u.shape != depth_mm.shape:
        raise ValueError("Expected one u and v coordinate per depth sample.")
    fx, fy = K[0, 0], K[1, 1]
    if not all(np.isfinite(f) and f > 0 for f in (fx, fy)):
        raise ValueError("Both focal lengths must be finite and positive.")

    z = np.asarray(depth_mm, dtype=np.float64)
    x = (np.asarray(u, dtype=np.float64) - K[0, 2]) * z / fx
    y = (np.asarray(v, dtype=np.float64) - K[1, 2]) * z / fy
    return np.column_stack((x, y, z))


def to_world(
    points_mm: np.ndarray, world_to_camera: np.ndarray, translation_mm: np.ndarray
) -> np.ndarray:
    """Invert P_camera = R P_world + t for points stored as rows.

    Parameters
    ----------
    points_mm : ndarray, shape (N, 3)
        Camera coordinates in mm.
    world_to_camera : ndarray, shape (3, 3)
        Rotation R into the frame of the points. For rectified points use
        R_rect @ R_left and rotate the translation by R_rect as well.
    translation_mm : ndarray, shape (3,) or (3, 1)
        World origin t in the same camera frame, in mm.

    Returns
    -------
    ndarray, shape (N, 3), dtype float64
        World coordinates in mm.
    """
    t = np.asarray(translation_mm, dtype=np.float64).reshape(3)
    return (points_mm - t) @ world_to_camera
