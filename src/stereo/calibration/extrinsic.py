"""World-to-camera poses and left-to-right epipolar geometry.

Equation numbers refer to 『ディジタル画像処理 改訂第二版』, §§15-1-3 and 15-5-1.
"""

import cv2
import numpy as np


def estimate_pose(
    world_mm: np.ndarray, pixels: np.ndarray, K: np.ndarray, distortion: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the pose of a stationary board by iterative PnP (§15-5-1).

    Parameters
    ----------
    world_mm : np.ndarray
        Board coordinates (N, 3) in mm.
    pixels : np.ndarray
        Corresponding observed (u, v) in px, shape (N, 2) or (N, 1, 2).
    K : np.ndarray
        Camera intrinsic matrix (3, 3) in pixel units.
    distortion : np.ndarray
        Lens coefficients (k1, k2, p1, p2, k3).

    Returns
    -------
    R : np.ndarray
        World-to-camera rotation (3, 3).
    t : np.ndarray
        World origin in the camera frame (3,) in mm. The camera center in
        world coordinates is -R.T @ t.

    Raises
    ------
    ValueError
        If point pairs are invalid, PnP fails or any corner is behind or
        on the camera plane.
    """
    world_mm = np.ascontiguousarray(world_mm, dtype=np.float64)
    pixels = np.ascontiguousarray(pixels, dtype=np.float64)
    count = len(world_mm)
    if (
        count < 4
        or world_mm.shape != (count, 3)
        or pixels.shape not in ((count, 2), (count, 1, 2))
    ):
        raise ValueError("Expected at least four matching board and image points.")
    if not np.isfinite(world_mm).all() or not np.isfinite(pixels).all():
        raise ValueError("Non-finite board or image coordinates.")

    # Use the original observations. solvePnP includes distortion in projection.
    success, rvec, tvec = cv2.solvePnP(
        world_mm, pixels, K, distortion, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        raise ValueError("Could not estimate the checkerboard pose.")

    R = cv2.Rodrigues(rvec)[0]
    t = tvec.ravel()
    camera_mm = world_mm @ R.T + t  # Eq. (15.2), one point per row.
    if not np.isfinite(camera_mm).all() or np.any(camera_mm[:, 2] <= 0):
        raise ValueError("Expected finite camera coordinates with positive depth.")
    return R, t


def relative_pose(
    left: tuple[np.ndarray, np.ndarray], right: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Transform left camera coordinates to right camera coordinates.

    Parameters
    ----------
    left, right : tuple of np.ndarray
        World-to-camera rotation (3, 3) and three-component translation
        in mm for each view of the same fixed board.

    Returns
    -------
    R21 : np.ndarray
        Left-to-right rotation (3, 3).
    t21 : np.ndarray
        Translation (3,) in mm such that P_right = R21 @ P_left + t21.
    """
    R1, t1 = left
    R2, t2 = right
    # Substituting P_world = R1.T @ (P_left - t1) into Eq. (15.2)
    # eliminates the board frame. Keep both translations one-dimensional.
    R21 = R2 @ R1.T
    t21 = np.reshape(t2, (3,)) - R21 @ np.reshape(t1, (3,))
    return R21, t21


def epipolar_matrices(
    rotation: np.ndarray,
    translation: np.ndarray,
    left_K: np.ndarray,
    right_K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the epipolar constraints for undistorted point pairs.

    Parameters
    ----------
    rotation : np.ndarray
        Left-to-right rotation (3, 3).
    translation : np.ndarray
        Left-to-right translation (3,) in mm.
    left_K, right_K : np.ndarray
        Left and right intrinsic matrices (3, 3) in pixel units.

    Returns
    -------
    essential : np.ndarray
        Matrix E (3, 3) for normalized rays x_right.T @ E @ x_left = 0.
    fundamental : np.ndarray
        Matrix F (3, 3) for homogeneous pixels m_right.T @ F @ m_left = 0.

    Raises
    ------
    ValueError
        If the translation is nonfinite or the camera centers coincide.
    np.linalg.LinAlgError
        If either intrinsic matrix is singular.
    """
    t = np.asarray(translation, dtype=np.float64).reshape(3)
    if not np.isfinite(t).all() or not t.any():
        raise ValueError("Epipolar geometry requires a finite nonzero baseline.")

    # Eqs. (15.17) and (15.18): [t]x maps a vector v to t cross v.
    tx, ty, tz = t
    skew_t = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]])
    essential = skew_t @ rotation

    # Eq. (15.22): solve K_right.T @ F @ K_left = E without forming inverses.
    ray_to_line = np.linalg.solve(right_K.T, essential)
    fundamental = np.linalg.solve(left_K.T, ray_to_line.T).T
    return essential, fundamental
