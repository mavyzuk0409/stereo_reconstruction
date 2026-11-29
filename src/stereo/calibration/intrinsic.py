"""Estimate camera intrinsic parameters from planar targets"""

import cv2
import numpy as np


def calibrate_intrinsics(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    image_size: tuple[int, int],
    *,
    min_views: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
]:
    """Estimate camera intrinsic and caliration poses.

    Parameters
    ----------
    object_points : list[np.ndarray]
        World coordinates in millimeters for each view, with shape (N, 3).
    image_points : list[np.ndarray]
        Corresponding image coordinates in pixels, with shape (N, 2) or (N, 1, 2).
    image_size : tuple[int, int]
        Image dimensions as (width, height).
    min_views : int
        Minimum required number of caliration views.

    Returns
    -------
    K : np.ndarray
        Camera intrinsic matrix with shape (3, 3).
    distortion_coefficients : np.ndarray
        Five distortion coeffiecients in the order (k1, k2, p1, p2, k3).
    rotation_matrices : np.ndarray
        World-to-camera translation vectors in millimeters, with shape (M, 3).
    rms_error_px : float
        Overall reprojection RMSE in pixels.

    Raises
    ------
    ValueError
        If the calibration data is invalid.
    RuntimeError
        If the estimated parameters are invalid.

    Notes
    -----
    Assumes a common intrinsic matrix and distortion model across all calibration views.
    """
    if min_views < 3:
        raise ValueError("At least three views are required.")

    if len(object_points) < min_views:
        raise ValueError(f"Insufficient calibration views: {len(object_points)} < {min_views}")

    width, height = image_size

    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions.")

    calibration_object_points = []
    calibration_image_points = []

    for points_3d, points_2d in zip(
        object_points,
        image_points,
        strict=True,
    ):
        points_3d = np.asarray(
            points_3d,
            dtype=np.float32,
        )
        points_2d = np.asarray(
            points_2d,
            dtype=np.float32,
        )

        if points_3d.ndim != 2 or points_3d.shape[1] != 3:
            raise ValueError("Expected object points (N, 3).")

        if points_2d.ndim == 3:
            if points_2d.shape[1:] != (1, 2):
                raise ValueError("Invalid image point shape.")

            points_2d = points_2d.reshape(-1, 2)

        if points_2d.ndim != 2 or points_2d.shape[1] != 2:
            raise ValueError("Expected image points (N, 2).")

        if len(points_3d) != len(points_2d):
            raise ValueError("Point counts must match.")

        if len(points_3d) < 4:
            raise ValueError("Insufficient point correspondences.")

        if not np.all(np.isfinite(points_3d)) or not np.all(np.isfinite(points_2d)):
            raise ValueError("Non-finite calibration points.")

        # OpenCV can initialize intrinsics automatically
        # for planar calibration targets on Z = 0.
        if not np.allclose(points_3d[:, 2], 0.0):
            raise ValueError("Expected a planar target on Z = 0.")

        calibration_object_points.append(np.ascontiguousarray(points_3d))
        calibration_image_points.append(np.ascontiguousarray(points_2d.reshape(-1, 1, 2)))

        # Use the standard five-coefficient distortion model.
        # Do not supply an assumed focal length from EXIF.
        (
            rms_error_px,
            K,
            distortion_coefficients,
            rotation_vectors,
            translation_vectors,
        ) = cv2.calibrateCamera(
            calibration_object_points,
            calibration_image_points,
            image_size,
            cameraMatrix=None,
            distCoeffs=None,
            flags=0,
        )

        K = np.asarray(K, dtype=np.float64)

        distortion_coefficients = np.asarray(distortion_coefficients, dtype=np.float64).reshape(-1)

        # Convert Rodrigues vectors into rotation matrices
        # for subsequent Numpy-based geometric operations.
        rotation_matrices = np.stack(
            [cv2.Rodrigues(rotation_vector)[0] for rotation_vector in rotation_vectors]
        )

        translation_vectors = np.asarray(
            translation_vectors,
            dtype=np.float64,
        ).reshape(-1, 3)

        estimated_arrays = (
            K,
            distortion_coefficients,
            rotation_matrices,
            translation_vectors,
        )

        if not np.isfinite(rms_error_px) or not all(
            np.all(np.isfinite(array)) for array in estimated_arrays
        ):
            raise RuntimeError("Non-finite calibration parameters.")

        if K[0, 0] <= 0 or K[1, 1] <= 0:
            raise RuntimeError("Invalid estimated focal lengths.")

        if distortion_coefficients.shape != (5,):
            raise RuntimeError("Unexpected distortion model.")

        return (
            K,
            distortion_coefficients,
            rotation_matrices,
            translation_vectors,
            float(rms_error_px),
        )
