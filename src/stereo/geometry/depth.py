"""Metric depth in the rectified left camera, following Eq. (15.39)."""

import numpy as np


def disparity_to_depth(
    disparity_px: np.ndarray, focal_length_px: float, baseline_mm: float
) -> np.ndarray:
    """Convert positive disparities to millimetres; invalid pixels remain NaN."""
    if not all(np.isfinite(x) and x > 0 for x in (focal_length_px, baseline_mm)):
        raise ValueError("Focal length and baseline must be finite and positive.")
    depth = np.full(disparity_px.shape, np.nan, dtype=np.float32)
    np.divide(
        focal_length_px * baseline_mm,
        disparity_px,
        out=depth,
        where=np.isfinite(disparity_px) & (disparity_px > 0),
    )
    return depth
