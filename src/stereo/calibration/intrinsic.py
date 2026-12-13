"""Estimate a shared camera model from different poses of a planar board.

For Z_w = 0, Eq. (15.33) of 『ディジタル画像処理 改訂第二版』 reduces to
H = K [r1 r2 t] before distortion. A single plane cannot determine the
third column of P in Eq. (15.30). Use multiple views as in Fig. 15.7.

Reference: Z. Zhang, "A Flexible New Technique for Camera Calibration",
IEEE TPAMI, 2000, Sec. 2.2.
"""

import cv2
import numpy as np


def _planar_correspondences(
    world_mm: np.ndarray, pixels: np.ndarray, view: int
) -> tuple[np.ndarray, np.ndarray]:
    """Check one view and provide contiguous float32 point pairs to OpenCV."""
    world_mm = np.ascontiguousarray(world_mm, dtype=np.float32)
    pixels = np.ascontiguousarray(pixels, dtype=np.float32)
    count = len(world_mm)
    if world_mm.shape != (count, 3) or pixels.shape not in ((count, 2), (count, 1, 2)):
        raise ValueError(f"View {view}: expected matching (N, 3) and (N, 2) points.")
    if count < 4:
        raise ValueError(f"View {view}: a homography needs at least four point pairs.")
    if not np.isfinite(world_mm).all() or not np.isfinite(pixels).all():
        raise ValueError(f"View {view}: non-finite calibration points.")
    if not np.allclose(world_mm[:, 2], 0.0):
        raise ValueError(f"View {view}: expected a planar target on Z = 0.")

    pixels = pixels.reshape(count, 2)
    # Collinear points constrain only a line in the plane.
    for points in (world_mm[:, :2], pixels):
        if np.linalg.matrix_rank(points[1:] - points[0]) < 2:
            raise ValueError(f"View {view}: calibration points are collinear.")
    return world_mm, pixels


def calibrate_intrinsics(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    image_size: tuple[int, int],
    *,
    min_views: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit one intrinsic matrix and lens model, with a separate pose per view.

    Parameters
    ----------
    object_points : list of np.ndarray
        Board coordinates (N_i, 3) in mm on Z = 0 for each of M views.
    image_points : list of np.ndarray
        Corresponding (u, v) pixels, shape (N_i, 2) or (N_i, 1, 2).
    image_size : tuple[int, int]
        Common image size (width, height) in pixels.
    min_views : int
        Minimum accepted view count for this experiment, at least three.
        The board must also be observed at different orientations.

    Returns
    -------
    K : np.ndarray
        Intrinsic matrix (3, 3) with focal lengths and principal point in px.
    distortion : np.ndarray
        Five coefficients in the order (k1, k2, p1, p2, k3).
    rotations : np.ndarray
        World-to-camera rotations (M, 3, 3), in input order.
    translations_mm : np.ndarray
        World-to-camera translations (M, 3) in mm, in input order.
    rmse_px : float
        Reprojection RMSE over all observed points in pixels.

    Raises
    ------
    ValueError
        If the view count, image dimensions or point pairs are invalid.
    RuntimeError
        If the estimated camera parameters are nonfinite or inconsistent
        with the five-coefficient model.
    """
    if min_views < 3:
        raise ValueError("The experiment requires at least three calibration views.")
    if len(object_points) < min_views:
        raise ValueError(
            f"Insufficient calibration views: {len(object_points)} < {min_views}"
        )
    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive.")

    board_points = []
    observed_pixels = []
    for view, (world, pixels) in enumerate(
        zip(object_points, image_points, strict=True)
    ):
        world_mm, uv = _planar_correspondences(world, pixels, view)
        board_points.append(world_mm)
        observed_pixels.append(uv)

    # Initialize from the planes, then minimize the joint reprojection error.
    # The default model estimates k1, k2, p1, p2, k3 with zero skew.
    rmse_px, K, distortion, rvecs, tvecs = cv2.calibrateCamera(
        board_points, observed_pixels, image_size, cameraMatrix=None, distCoeffs=None
    )
    distortion = distortion.ravel()
    rotations = np.stack([cv2.Rodrigues(vector)[0] for vector in rvecs])
    translations_mm = np.asarray(tvecs).reshape(-1, 3)

    if distortion.size != 5:
        raise RuntimeError("Expected five lens distortion coefficients.")
    if not all(
        np.isfinite(a).all()
        for a in (K, distortion, rotations, translations_mm, rmse_px)
    ):
        raise RuntimeError("Non-finite calibration result.")
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        raise RuntimeError("Estimated focal lengths must be positive.")

    return K, distortion, rotations, translations_mm, float(rmse_px)
