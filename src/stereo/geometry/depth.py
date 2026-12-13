"""Triangulate rectified stereo correspondences along the left optical axis."""

import numpy as np


def disparity_to_depth(
    disparity_px: np.ndarray, focal_length_px: float, baseline_mm: float
) -> np.ndarray:
    """Compute Z = f_x b / d for a parallel pair with common intrinsics (15.39).

    Parameters
    ----------
    disparity_px : ndarray
        Horizontal disparity u_left - u_right in pixels.
    focal_length_px : float
        Horizontal focal length of the rectified cameras in pixels.
    baseline_mm : float
        Distance between the optical centers in millimetres.

    Returns
    -------
    ndarray, dtype float32
        Axial depth in mm with the input shape. Nonpositive or nonfinite
        disparities have no finite forward solution and yield NaN.

    Raises
    ------
    ValueError
        If focal length or baseline is nonpositive or nonfinite.
    """
    if not all(np.isfinite(x) and x > 0 for x in (focal_length_px, baseline_mm)):
        raise ValueError("Focal length and baseline must be finite and positive.")

    # Round only the final depth to the storage precision of the dense map.
    scale = np.float64(focal_length_px) * baseline_mm
    depth = np.full(disparity_px.shape, np.nan, dtype=np.float32)
    np.divide(
        scale,
        disparity_px,
        dtype=np.float64,
        out=depth,
        where=np.isfinite(disparity_px) & (disparity_px > 0),
    )
    return depth
