"""Rectify a calibrated stereo pair at the original image resolution.

The target geometry follows 『ディジタル画像処理 改訂第二版』 §§15-3-2, 15-3-3.
Points move from measured to rectified pixels. Image sampling follows the
opposite direction (§8-3) so each output pixel is interpolated only once.
"""

import numpy as np

from ..image_processing import bilinear
from .distortion import distort_normalized_points, undistort_normalized_points


def rectifying_rotations(
    rotation: np.ndarray, translation: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Align both cameras with the baseline as in Fig. 15.10.

    Parameters
    ----------
    rotation, translation : np.ndarray
        Left-to-right pose P_R = R21 P_L + t21, with a (3, 3) rotation
        and a three-component translation in mm.

    Returns
    -------
    left, right : np.ndarray
        Rotations (3, 3) from each camera to the common axis directions.
        In these frames X_R = X_L - baseline_mm, Y_R = Y_L and Z_R = Z_L.
    baseline_mm : float
        Distance between the optical centers in mm.

    Raises
    ------
    ValueError
        If the centers coincide or the optical axes and baseline cannot
        define a stable common orientation.
    """
    # Set P_R = 0 to express the right optical center in the left frame.
    R21 = np.asarray(rotation, dtype=np.float64)
    t21 = np.asarray(translation, dtype=np.float64).reshape(3)
    center_right_mm = -R21.T @ t21
    baseline_mm = np.linalg.norm(center_right_mm)
    if not np.isfinite(baseline_mm) or baseline_mm < 1e-8:
        raise ValueError("Rectification needs two distinct camera centers.")

    # Fix the remaining rotation about X by projecting the sum of the
    # two optical axes onto the plane perpendicular to the baseline.
    x_axis = center_right_mm / baseline_mm
    forward = np.array([0.0, 0.0, 1.0]) + R21[2]
    y_axis = np.cross(forward, x_axis)
    y_norm = np.linalg.norm(y_axis)
    if y_norm < 1e-8:
        raise ValueError(
            "The baseline and optical axes do not define a common image plane."
        )
    y_axis /= y_norm
    z_axis = np.cross(x_axis, y_axis)

    left = np.stack((x_axis, y_axis, z_axis))
    right = left @ R21.T
    return left, right, float(baseline_mm)


def rectify_points(
    pixels: np.ndarray,
    K: np.ndarray,
    distortion: np.ndarray,
    rotation: np.ndarray,
    rectified_K: np.ndarray,
) -> np.ndarray:
    """Map measured pixels onto the common image plane.

    Parameters
    ----------
    pixels : np.ndarray
        Observed (u, v) in px, shape (..., 2).
    K, rectified_K : np.ndarray
        Original and common intrinsic matrices (3, 3) in px.
    distortion : np.ndarray
        Coefficients (k1, k2, p1, p2, k3) of the original lens.
    rotation : np.ndarray
        Rotation (3, 3) from the original to the rectified camera.

    Returns
    -------
    np.ndarray
        Float64 rectified (u, v) in px, shape (N, 2), without clipping.

    Raises
    ------
    ValueError
        If the pixel layout is invalid or a ray has no finite forward projection.
    """
    pixels = np.asarray(pixels, dtype=np.float64)
    if pixels.shape[-1:] != (2,):
        raise ValueError("Expected pixel coordinates with shape (..., 2).")

    # Eq. (15.6) gives distorted normalized coordinates for a measured pixel.
    centered = pixels.reshape(-1, 2) - K[:2, 2]
    distorted = np.linalg.solve(K[:2, :2], centered.T).T
    normalized = undistort_normalized_points(distorted, distortion)
    rays = np.column_stack((normalized, np.ones(len(normalized))))

    projected = rays @ rotation.T @ rectified_K.T
    depth = projected[:, 2:3]
    if not np.isfinite(projected).all() or np.any(depth <= 0):
        raise ValueError("Expected finite rectified rays with positive depth.")
    return projected[:, :2] / depth


def _source_pixels(
    rays: np.ndarray, K: np.ndarray, distortion: np.ndarray, height: int, width: int
) -> np.ndarray:
    """Project original-camera rays, marking non-forward directions as invalid."""
    depth = rays[..., 2:3]
    front = depth > 0
    normalized = np.zeros_like(rays[..., :2])
    np.divide(rays[..., :2], depth, out=normalized, where=front)
    distorted = distort_normalized_points(normalized, distortion)
    source = distorted @ K[:2, :2].T + K[:2, 2]
    source[~front[..., 0]] = np.nan

    # Roundoff in K and its inverse can put an exact border pixel just
    # outside the closed sampling interval, even for the identity map.
    # Allow eight float64 steps at image scale for the solve and projection.
    tolerance_px = 8 * np.spacing(float(max(height, width)))
    for coordinate, last in ((source[..., 0], width - 1), (source[..., 1], height - 1)):
        coordinate[(-tolerance_px <= coordinate) & (coordinate < 0)] = 0
        coordinate[(last < coordinate) & (coordinate <= last + tolerance_px)] = last
    return source


def rectify_image(
    rgb: np.ndarray,
    K: np.ndarray,
    distortion: np.ndarray,
    rotation: np.ndarray,
    rectified_K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample the original RGB image by inverse mapping and Eq. (8.29).

    Parameters
    ----------
    rgb : np.ndarray
        Original uint8 RGB pixels (H, W, 3).
    K, distortion, rotation, rectified_K : np.ndarray
        Same camera model and forward rotation as in rectify_points.

    Returns
    -------
    output : np.ndarray
        Rectified uint8 RGB pixels (H, W, 3). Invalid samples are zero.
    valid : np.ndarray
        Boolean mask (H, W) of forward rays inside the original image,
        including the last row and column. Black samples can be valid.

    Raises
    ------
    ValueError
        If the input is not a nonempty uint8 RGB image.
    np.linalg.LinAlgError
        If the common intrinsic matrix is singular.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("Expected a non-empty uint8 RGB image.")
    height, width = rgb.shape[:2]
    output = np.empty_like(rgb)
    valid = np.empty((height, width), dtype=bool)

    # Each row [u, v, 1] maps to the original ray via K_rect^(-T) R.
    # Expand the three terms to avoid a dense homogeneous pixel grid.
    pixel_to_ray = np.linalg.solve(
        np.asarray(rectified_K, dtype=np.float64).T, rotation
    )
    column_term = np.arange(width)[:, None] * pixel_to_ray[0]
    strip_height = 64
    for top in range(0, height, strip_height):
        rows = slice(top, min(top + strip_height, height))
        v = np.arange(rows.start, rows.stop)
        rays = column_term + v[:, None, None] * pixel_to_ray[1]
        rays += pixel_to_ray[2]
        source = _source_pixels(rays, K, distortion, height, width)
        samples, inside = bilinear(rgb, source[..., 0], source[..., 1])
        output[rows] = np.rint(samples)
        valid[rows] = inside
    return output, valid
