"""Estimate world-to-camera poses of the same stationary calibration board."""

import cv2
import numpy as np


def estimate_pose(
    world_mm: np.ndarray, pixels: np.ndarray, K: np.ndarray, distortion: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return R and t (mm) such that camera = R @ world + t."""
    success, rotation_vector, translation = cv2.solvePnP(
        world_mm, pixels, K, distortion
    )
    if not success:
        raise ValueError("Could not estimate the checkerboard pose.")
    rotation = cv2.Rodrigues(rotation_vector)[0]
    translation = translation.ravel()
    camera_mm = world_mm @ rotation.T + translation
    if not np.isfinite(camera_mm).all() or np.any(camera_mm[:, 2] <= 0):
        raise ValueError(
            "Board pose places corners outside the camera's viewing half-space."
        )
    return rotation, translation


def relative_pose(left: tuple, right: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Return the rigid transform from left to right camera coordinates."""
    left_rotation, left_translation = left
    right_rotation, right_translation = right
    rotation = right_rotation @ left_rotation.T
    return rotation, right_translation - rotation @ left_translation


def epipolar_matrices(
    rotation: np.ndarray,
    translation: np.ndarray,
    left_K: np.ndarray,
    right_K: np.ndarray,
) -> tuple:
    """Return E and F for undistorted rays/pixels, Eqs. (15.18)–(15.23)."""
    tx, ty, tz = translation
    cross = np.array([[0.0, -tz, ty], [tz, 0.0, -tx], [-ty, tx, 0.0]])
    essential = cross @ rotation
    fundamental = np.linalg.inv(right_K).T @ essential @ np.linalg.inv(left_K)
    return essential, fundamental
