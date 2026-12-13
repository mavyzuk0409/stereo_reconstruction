"""Project world points and measure reprojection errors in pixels.

Equation numbers refer to 『ディジタル画像処理 改訂第二版』, §15-1-1.
"""

from collections.abc import Sequence

import numpy as np

from ..geometry.distortion import distort_normalized_points


def project_points(
    object_points: np.ndarray,
    K: np.ndarray,
    distortion_coefficients: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Project world points into the original camera image.

    Parameters
    ----------
    object_points : np.ndarray
        World coordinates (N, 3) in mm, one point per row.
    K : np.ndarray
        Intrinsic matrix (3, 3) with focal lengths and principal point in px.
    distortion_coefficients : np.ndarray
        Forward lens distortion coefficients (k1, k2, p1, p2, k3).
    R : np.ndarray
        World-to-camera rotation (3, 3).
    t : np.ndarray
        Three-component world-to-camera translation in mm.

    Returns
    -------
    np.ndarray
        Float64 pixel coordinates (N, 2) in (u, v) order.

    Raises
    ------
    ValueError
        If inputs are empty, malformed or nonfinite, any camera depth is
        nonpositive, or a projected coordinate is nonfinite.
    """
    object_points = np.asarray(object_points, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(-1)

    if object_points.shape[1:] != (3,) or object_points.size == 0:
        raise ValueError("Expected a non-empty array of world points (N, 3).")
    if K.shape != (3, 3) or R.shape != (3, 3) or t.shape != (3,):
        raise ValueError("Expected K and R of shape (3, 3) and a 3-component t.")
    if not all(np.isfinite(array).all() for array in (object_points, K, R, t)):
        raise ValueError("Non-finite world coordinates or camera parameters.")

    # Eq. (15.2): transposing P_c = R P_w + t puts each point in a row.
    camera_points = object_points @ R.T + t
    depth_mm = camera_points[:, 2:3]
    if np.any(depth_mm <= 0):
        raise ValueError("Non-positive camera depth.")

    # Eq. (15.1): (x, y) = (X/Z, Y/Z). The lens model acts in this plane.
    normalized = camera_points[:, :2] / depth_mm
    distorted = distort_normalized_points(normalized, distortion_coefficients)

    # Solve Eq. (15.6) for (u, v). Zero distortion gives Eq. (15.7).
    pixels = distorted @ K[:2, :2].T + K[:2, 2]
    if not np.isfinite(pixels).all():
        raise ValueError("Non-finite projected coordinates.")
    return pixels


def compute_reprojection_errors(
    object_points: Sequence[np.ndarray],
    image_points: Sequence[np.ndarray],
    K: np.ndarray,
    distortion_coefficients: np.ndarray,
    rotation_matrices: Sequence[np.ndarray] | np.ndarray,
    translation_vectors: Sequence[np.ndarray] | np.ndarray,
) -> tuple[float, np.ndarray]:
    """Measure the RMS Euclidean distance between observations and projections.

    Parameters
    ----------
    object_points : sequence of np.ndarray
        World coordinates (N_i, 3) in mm for each of M views.
    image_points : sequence of np.ndarray
        Corresponding (u, v) observations in px, (N_i, 2) or (N_i, 1, 2).
    K : np.ndarray
        Shared intrinsic matrix (3, 3).
    distortion_coefficients : np.ndarray
        Shared coefficients (k1, k2, p1, p2, k3).
    rotation_matrices : sequence of np.ndarray or np.ndarray
        World-to-camera rotations (M, 3, 3).
    translation_vectors : sequence of np.ndarray or np.ndarray
        World-to-camera translations (M, 3) in mm.

    Returns
    -------
    global_rmse_px : float
        RMSE over all points, with equal weight per observation.
    per_view_rmse_px : np.ndarray
        Float64 RMSE per view in input order, shape (M,).

    Raises
    ------
    ValueError
        If there are no views, observations and poses do not correspond,
        or a projection or observation is invalid.
    """
    num_views = len(object_points)
    if num_views == 0:
        raise ValueError("No calibration views provided.")

    views = zip(
        object_points, image_points, rotation_matrices, translation_vectors, strict=True
    )
    per_view_rmse_px = np.empty(num_views, dtype=np.float64)
    total_squared_error = 0.0
    total_points = 0

    for index, (world, observed, R, t) in enumerate(views):
        projected = project_points(world, K, distortion_coefficients, R, t)
        count = len(projected)
        observed = np.asarray(observed, dtype=np.float64)
        # Remove only OpenCV's singleton axis, even for a single point.
        if observed.shape == (count, 1, 2):
            observed = observed[:, 0, :]
        if observed.shape != projected.shape:
            raise ValueError(f"View {index}: expected {count} observed (u, v) pairs.")
        if not np.isfinite(observed).all():
            raise ValueError(f"View {index}: non-finite observed coordinates.")

        # Each point contributes du² + dv² and counts once in the denominator.
        residual_px = observed - projected
        squared_distances = np.sum(residual_px**2, axis=1)
        squared_error = float(squared_distances.sum())
        per_view_rmse_px[index] = np.sqrt(squared_error / count)
        total_squared_error += squared_error
        total_points += count

    global_rmse_px = float(np.sqrt(total_squared_error / total_points))
    return global_rmse_px, per_view_rmse_px
