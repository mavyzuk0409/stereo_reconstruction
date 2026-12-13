"""Reject correspondences that disagree when matching in the reverse direction."""

import numpy as np


def consistent_disparity(
    left_px: np.ndarray, right_px: np.ndarray, tolerance_px: float
) -> np.ndarray:
    """Check dL(u,v) against positive dR(u-dL,v); use NaN for rejected pixels."""
    if (
        left_px.shape != right_px.shape
        or not np.isfinite(tolerance_px)
        or tolerance_px < 0
    ):
        raise ValueError("Expected aligned disparity maps and a nonnegative tolerance.")
    height, width = left_px.shape
    result = np.full_like(left_px, np.nan, dtype=np.float32)
    for v in range(height):
        u = np.flatnonzero(np.isfinite(left_px[v]) & (left_px[v] > 0))
        target = u - np.rint(left_px[v, u]).astype(np.int64)
        inside = (target >= 0) & (target < width)
        u, target = u[inside], target[inside]
        reverse = right_px[v, target]
        keep = (
            np.isfinite(reverse)
            & (reverse > 0)
            & (np.abs(left_px[v, u] - reverse) <= tolerance_px)
        )
        result[v, u[keep]] = left_px[v, u[keep]]
    return result
