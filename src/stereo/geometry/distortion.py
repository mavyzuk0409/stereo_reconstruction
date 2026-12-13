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

    if normalized_points.ndim == 0 or normalized_points.shape[-1] != 2:
        raise ValueError("Expected points with shape (..., 2).")

    if coefficients.shape != (5,):
        raise ValueError("Expected five distortion coefficients.")

    if not np.all(np.isfinite(coefficients)):
        raise ValueError("Non-finite distortion coefficients.")

    k1, k2, p1, p2, k3 = coefficients

    x = normalized_points[..., 0]
    y = normalized_points[..., 1]

    radius_squared = x**2 + y**2

    # Evaluate the radial polynomial in nested form to
    # avoid explicitly allocating arrays for r^4 and r^6.
    radial_scale = 1.0 + radius_squared * (
        k1 + radius_squared * (k2 + radius_squared * k3)
    )

    tangential_x = 2.0 * p1 * x * y + p2 * (radius_squared + 2.0 * x**2)

    tangential_y = p1 * (radius_squared + 2.0 * y**2) + 2.0 * p2 * x * y

    distorted_x = x * radial_scale + tangential_x
    distorted_y = y * radial_scale + tangential_y

    return np.stack(
        (distorted_x, distorted_y),
        axis=-1,
    )


def undistort_normalized_points(
    points: np.ndarray, coefficients: np.ndarray
) -> np.ndarray:
    """Invert forward lens distortion for sparse measured points by Newton iteration."""
    target = np.asarray(points, dtype=np.float64)
    estimate = target.copy()
    step = 1e-6
    for _ in range(20):
        value = distort_normalized_points(estimate, coefficients)
        residual = value - target
        if np.max(np.abs(residual)) < 1e-12:
            return estimate
        derivatives = [
            (distort_normalized_points(estimate + offset, coefficients) - value) / step
            for offset in np.eye(2) * step
        ]
        jacobian = np.stack(derivatives, axis=-1)
        estimate -= np.linalg.solve(jacobian, residual[..., None])[..., 0]
    raise ValueError("Lens inversion did not converge for measured corners.")
