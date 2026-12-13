"""Evaluate camera geometry using reprojection errors."""

import numpy as np

from ..geometry.distortion import distort_normalized_points


def project_points(
    object_points: np.ndarray,
    K: np.ndarray,
    distortion_coefficients: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Project world points into distorted image coordinates.

    Parameters
    ----------
    object_points : np.ndarray
        World coordinates with shape (N, 3), in millimeters.
    K : np.ndarray
        Camera intrinsic matrix with shape (3, 3).
    distortion_coefficients : np.ndarray
        Five radial and tangential distortion coefficients.
    R : np.ndarray
        World-to-camera rotation matrix with shape (3, 3).
    t : np.ndarray
        World-to-camera translation vector in millimeters.

    Returns
    -------
    np.ndarray
        Projected image points with shape (N, 2), in pixels.

    Raises
    ------
    ValueError
        If the point or parameter shape are invalid, or if
        any object points has non-positive camera depth.
    """
    object_points = np.asarray(
        object_points,
        dtype=np.float64,
    )
    K = np.asarray(K, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(-1)

    if object_points.ndim != 2 or object_points.shape[1] != 3 or len(object_points) == 0:
        raise ValueError("Expected non-empty points (N, 3).")

    if K.shape != (3, 3) or R.shape != (3, 3):
        raise ValueError("Invalid camera matrix shape.")

    if t.shape != (3,):
        raise ValueError("Invalid translation vector shape.")

    if not all(np.all(np.isfinite(array)) for array in (object_points, K, R, t)):
        raise ValueError("Non-finite projection parameters.")

    # Row-vector representation of Pc = R Pw + t
    camera_points = object_points @ R.T + t

    depth_mm = camera_points[:, 2]

    # Points behind the camera cannot represent observed
    # checkerboard corners in this projection model.
    if np.any(depth_mm <= 0):
        raise ValueError("Non-positive camera depth.")

    normalized_points = camera_points[:, :2] / depth_mm[:, None]

    distorted_points = distort_normalized_points(
        normalized_points,
        distortion_coefficients,
    )

    # Apply focal lengths and principal points in pixel units.
    projected_points = distorted_points @ K[:2, :2].T + K[:2, 2]

    if not np.all(np.isfinite(projected_points)):
        raise ValueError("Non-finite projected points.")

    return projected_points


def compute_reprojection_errors(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    K: np.ndarray,
    distortion_coefficients: np.ndarray,
    rotation_matrices: list[np.ndarray],
    translation_vectors: list[np.ndarray],
) -> tuple[float, np.ndarray]:
    """Compute global and per-view reprojection RMSE.

    Parameters
    ----------
    object_points : list[np.ndarray]
        World points with shape (N, 3) for each view.
    image_points : list[np.ndarray]
        Observed image points with shape (N, 2) or (N, 1, 2)
    K : np.ndarray
        Camera intrinsic matrix.
    distortion_coefficients : np.ndarray
        Five lens distortion coefficients.
    rotation_matrices : list[np.ndarray]
        World-to-camera rotations with shape (M, 3, 3).
    translation_vectors : list[np.ndarray]
        World-to-camera translations with shape (M, 3).

    Returns
    -------
    global_rmse_px : float
        RMSE over all observed points, in pixels.
    per_view_rmse_px : np.ndarray
        RMSE for each calibration view, with shape (M,).
    """
    num_views = len(object_points)

    if num_views == 0:
        raise ValueError("No calibration views provided.")

    if not (len(image_points) == len(rotation_matrices) == len(translation_vectors) == num_views):
        raise ValueError("Inconsistent calibration view counts.")

    per_view_rmse_px = np.empty(
        num_views,
        dtype=np.float64,
    )

    total_squared_error = 0.0
    total_num_points = 0

    for index, (points_3d, points_2d, R, t) in enumerate(
        zip(
            object_points,
            image_points,
            rotation_matrices,
            translation_vectors,
            strict=True,
        )
    ):
        observed_points = np.asarray(
            points_2d,
            dtype=np.float64,
        )

        if observed_points.ndim == 3 and observed_points.shape[1:] == (1, 2):
            observed_points = observed_points.reshape(-1, 2)

        projected_points = project_points(
            points_3d,
            K,
            distortion_coefficients,
            R,
            t,
        )

        if observed_points.shape != projected_points.shape:
            raise ValueError("Observed points shape mismatch.")

        if not np.all(np.isfinite(observed_points)):
            raise ValueError("Non-finite observed coordinates.")

        residuals = observed_points - projected_points

        # Sum the squared horizontal and vertical residuals
        # to obtain the squared Euclidean error per points
        squared_error = np.sum(residuals**2, axis=1)

        squared_error_sum = float(np.sum(squared_error))

        num_points = len(observed_points)

        per_view_rmse_px[index] = np.sqrt(squared_error_sum / num_points)

        total_squared_error += squared_error_sum
        total_num_points += num_points

    global_rmse_px = float(np.sqrt(total_squared_error / total_num_points))

    return global_rmse_px, per_view_rmse_px
