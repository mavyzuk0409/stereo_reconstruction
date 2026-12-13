"""Map normalized image coordinates through the calibrated lens.

In 『ディジタル画像処理 改訂第二版』 §15-1-1, Eq. (15.1) gives (X/Z, Y/Z).
Apply the OpenCV five-coefficient model in this plane before converting
to pixels with Eq. (15.6). Zero distortion recovers Eq. (15.7).

https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html
"""

import numpy as np


def _validated_inputs(
    points: np.ndarray, coefficients: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Check the coordinate axis and the calibrated model once per call."""
    points = np.asarray(points, dtype=np.float64)
    coefficients = np.asarray(coefficients, dtype=np.float64).ravel()
    if points.shape[-1:] != (2,):
        raise ValueError("Expected points with shape (..., 2).")
    if coefficients.size != 5:
        raise ValueError("Expected five distortion coefficients.")
    if not np.isfinite(coefficients).all() or not np.isfinite(points).all():
        raise ValueError("Non-finite distortion coefficients or coordinates.")
    return points, coefficients


def _radial_scale(r2: np.ndarray, k1: float, k2: float, k3: float) -> np.ndarray:
    """Evaluate g = 1 + k1 r² + k2 r⁴ + k3 r⁶ without storing higher powers."""
    return 1 + r2 * (k1 + r2 * (k2 + r2 * k3))


def _distort(points: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Evaluate the same forward map for image strips and Newton residuals."""
    k1, k2, p1, p2, k3 = coefficients
    x, y = points[..., 0], points[..., 1]
    x2, y2 = x * x, y * y
    r2 = x2 + y2
    g = _radial_scale(r2, k1, k2, k3)

    distorted = np.empty_like(points)
    distorted[..., 0] = x * g + (2 * p1 * x * y + p2 * (r2 + 2 * x2))
    distorted[..., 1] = y * g + (p1 * (r2 + 2 * y2) + 2 * p2 * x * y)
    return distorted


def distort_normalized_points(
    normalized_points: np.ndarray,
    distortion_coefficients: np.ndarray,
) -> np.ndarray:
    """Apply radial and tangential distortion before pixel projection.

    Parameters
    ----------
    normalized_points : np.ndarray
        Undistorted (x, y) coordinates of shape (..., 2).
    distortion_coefficients : np.ndarray
        Five coefficients in calibration order (k1, k2, p1, p2, k3).

    Returns
    -------
    np.ndarray
        Distorted normalized coordinates, float64 with the input shape.

    Raises
    ------
    ValueError
        If the coordinate shape, coefficient count or input values are invalid.
    """
    points, coefficients = _validated_inputs(normalized_points, distortion_coefficients)
    return _distort(points, coefficients)


def _jacobian(points: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Differentiate the forward map with respect to x and y at each point."""
    k1, k2, p1, p2, k3 = coefficients
    x, y = points[:, 0], points[:, 1]
    r2 = x * x + y * y
    g = _radial_scale(r2, k1, k2, k3)
    # The radial part contributes g I + 2 (dg/d(r²)) [x, y]ᵀ [x, y].
    dg = k1 + r2 * (2 * k2 + 3 * k3 * r2)
    J = np.empty((len(points), 2, 2), dtype=np.float64)
    J[:, 0, 0] = g + 2 * x * x * dg + 2 * p1 * y + 6 * p2 * x
    J[:, 1, 1] = g + 2 * y * y * dg + 6 * p1 * y + 2 * p2 * x
    J[:, 0, 1] = J[:, 1, 0] = 2 * (x * y * dg + p1 * x + p2 * y)
    return J


def undistort_normalized_points(
    points: np.ndarray, coefficients: np.ndarray
) -> np.ndarray:
    """Recover the local inverse near each measured point by Newton iteration.

    Parameters
    ----------
    points : np.ndarray
        Distorted normalized coordinates of shape (..., 2).
    coefficients : np.ndarray
        Five coefficients in calibration order (k1, k2, p1, p2, k3).

    Returns
    -------
    np.ndarray
        Undistorted float64 coordinates of the same shape. Both components
        of the forward residual must be below 1e-12 in normalized units.

    Raises
    ------
    ValueError
        If inputs are invalid or a residual fails to converge in 20 updates.
    np.linalg.LinAlgError
        If a Newton step encounters a singular Jacobian.
    """
    target, coefficients = _validated_inputs(points, coefficients)
    measured = target.reshape(-1, 2)
    estimate = measured.copy()
    max_updates = 20
    for step in range(max_updates + 1):
        residual = _distort(estimate, coefficients) - measured
        if np.all(np.abs(residual) < 1e-12):
            return estimate.reshape(target.shape)
        if step == max_updates:
            break

        # Solve J Δ = D(x, y) - measured without forming the inverse of J.
        J = _jacobian(estimate, coefficients)
        delta = np.linalg.solve(J, residual[..., None])
        estimate -= delta[..., 0]

    raise ValueError("Lens inversion did not converge for measured corners.")
