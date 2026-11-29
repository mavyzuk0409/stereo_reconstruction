"""Apply lens distortion models to normalized coordinates."""

import numpy as np


def distort_normalized_points(
    normalized_points: np.ndarray,
    distortion_coefficients: np.ndarray,
) -> np.ndarray:
    """Apply radial and tangential lens distortion.

    Parameters
    ----------
    normalized_points : np.ndarray
        Undistorted normalized image coordinates with
        shape (..., 2).
    distortion_coefficients : np.ndarray
        Coefficients in the order (k1, k2, p1, p2, k3).

    Returns
    -------
    np.ndarray
        Distorted normalized coordinates with the same shape.

    Raises
    ------
    ValueError
        If the point shape or distortion model is invalid.

    Notes
    -----
    This is a forward distortion model. It does not perform
    inverse distortion or image resampling.
    """
    normalized_points = np.asarray(
        normalized_points,
        dtype=np.float64,
    )
    coefficients = np.asarray(
        distortion_coefficients,
        dtype=np.float64,
    ).reshape(-1)

    if (
        normalized_points.ndim == 0
        or normalized_points.shape[-1] != 2
    ):