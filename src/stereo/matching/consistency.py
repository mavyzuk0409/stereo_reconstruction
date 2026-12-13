"""Check corresponding disparities on each rectified scanline."""

import numpy as np


def consistent_disparity(
    left_px: np.ndarray, right_px: np.ndarray, tolerance_px: float
) -> np.ndarray:
    """Keep a left disparity when the reverse match agrees within tolerance.

    Parameters
    ----------
    left_px, right_px : ndarray, shape (H, W)
        Both views store positive d = u_left - u_right in pixels.
    tolerance_px : float
        Maximum absolute difference between the two disparities in pixels.

    Returns
    -------
    ndarray, shape (H, W), dtype float32
        Left disparities in pixels. Out-of-bounds, nonpositive, nonfinite
        and inconsistent matches become NaN.

    Raises
    ------
    ValueError
        If maps are not aligned 2-D arrays or tolerance is negative or nonfinite.
    """
    if left_px.ndim != 2 or left_px.shape != right_px.shape:
        raise ValueError("Expected two disparity maps with the same (H, W) shape.")
    if not np.isfinite(tolerance_px) or tolerance_px < 0:
        raise ValueError("Disparity tolerance must be finite and nonnegative.")

    result = np.full(left_px.shape, np.nan, dtype=np.float32)
    columns = np.arange(left_px.shape[1])
    for v, (left, right) in enumerate(zip(left_px, right_px, strict=True)):
        left = np.asarray(left, dtype=np.float64)
        # Round only for indexing. Check bounds before converting to integers.
        shift = np.rint(left)
        u = np.flatnonzero((left > 0) & (shift <= columns))
        u_right = u - shift[u].astype(np.intp)

        # Compare unrounded values in floating point to avoid unsigned wraparound.
        reverse = right[u_right]
        keep = (reverse > 0) & (np.abs(left[u] - reverse) <= tolerance_px)
        result[v, u[keep]] = left[u[keep]]
    return result
