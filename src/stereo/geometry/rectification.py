"""Construct parallel cameras and inverse-map original-resolution RGB images."""

import numpy as np

from ..image_processing import bilinear
from .distortion import distort_normalized_points, undistort_normalized_points


def rectifying_rotations(rotation: np.ndarray, translation: np.ndarray) -> tuple:
    """Align +X with the baseline and +Z with the mean forward viewing direction."""
    center_right = -rotation.T @ translation
    baseline_mm = np.linalg.norm(center_right)
    if not np.isfinite(baseline_mm) or baseline_mm < 1e-8:
        raise ValueError("Rectification needs two distinct camera centers.")
    x_axis = center_right / baseline_mm
    forward = np.array([0.0, 0.0, 1.0]) + rotation[2]
    y_axis = np.cross(forward, x_axis)
    if np.linalg.norm(y_axis) < 1e-8:
        raise ValueError(
            "The baseline and optical axes do not define a common image plane."
        )
    y_axis /= np.linalg.norm(y_axis)
    left = np.stack((x_axis, y_axis, np.cross(x_axis, y_axis)))
    return left, left @ rotation.T, float(baseline_mm)


def rectify_points(
    pixels: np.ndarray,
    K: np.ndarray,
    distortion: np.ndarray,
    rotation: np.ndarray,
    rectified_K: np.ndarray,
) -> np.ndarray:
    """Map observed pixels through inverse distortion into rectified pixel coordinates."""
    normalized = np.linalg.solve(K[:2, :2], (pixels.reshape(-1, 2) - K[:2, 2]).T).T
    rays = np.column_stack(
        (undistort_normalized_points(normalized, distortion), np.ones(len(normalized)))
    )
    projected = rays @ rotation.T @ rectified_K.T
    if np.any(projected[:, 2] <= 0):
        raise ValueError("Board lies behind the rectified image plane.")
    return projected[:, :2] / projected[:, 2, None]


def rectify_image(
    rgb: np.ndarray,
    K: np.ndarray,
    distortion: np.ndarray,
    rotation: np.ndarray,
    rectified_K: np.ndarray,
) -> tuple:
    """Return rectified RGB and geometric validity; sample the source once per pixel."""
    height, width = rgb.shape[:2]
    output = np.empty_like(rgb)
    valid = np.empty((height, width), dtype=bool)
    inverse_map = rotation.T @ np.linalg.inv(rectified_K)
    columns = np.arange(width)
    for top in range(0, height, 64):
        rows = np.arange(top, min(top + 64, height))
        u, v = np.meshgrid(columns, rows)
        rays = np.stack((u, v, np.ones_like(u)), axis=-1) @ inverse_map.T
        front = rays[..., 2] > 0
        normalized = rays[..., :2] / np.where(front, rays[..., 2], 1)[..., None]
        source = (
            distort_normalized_points(normalized, distortion) @ K[:2, :2].T + K[:2, 2]
        )
        samples, inside = bilinear(rgb, source[..., 0], source[..., 1])
        valid[rows] = front & inside
        output[rows] = np.where(valid[rows, :, None], np.rint(samples), 0).astype(
            np.uint8
        )
    return output, valid
