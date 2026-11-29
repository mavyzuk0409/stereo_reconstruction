"""Generate and detect checkerboad calibration points."""

import cv2
import numpy as np

from ..image_processing import bilinear, rgb_to_gray


class BoardOrientationError(ValueError):
    """Indicate a failed checkerboard orientation estimate."""


def board_object_points(
    board_inner: tuple[int, int],
    square_size_mm: float,
) -> np.ndarray:
    """Generate planar checkerboard object points.

    Parameters
    ----------
    board_inner : tuple[int, int]
        Number of inner corners as (columns, rows).
    square_size_mm : float
        Physical side length of a checkerboard square in mm.

    Returns
    -------
    np.ndarray
        Object Points with shape (N, 3) and dtype float32.
        All points lie on the plane Z = 0.

    Raise
    ------
    ValueError
        If the checkerboard parameters are invalid.

    Notes
    -----
    Points are stored in row-major order to correspond to
    the ordered image points returned by OpenCV.
    """
    columns, rows = board_inner

    if columns < 2 or rows < 2 or not np.isfinite(square_size_mm) or square_size_mm <= 0:
        raise ValueError("Invalid checkerboard parameters.")

    num_corners = columns * rows

    # OpenCV calibration expects single-precision point arrays.
    # The third coordinate remains zero.
    object_points = np.zeros((num_corners, 3), dtype=np.float32)

    row_indices, columns_indices = np.indices((rows, columns))

    object_points[:, 0] = columns_indices.ravel() * square_size_mm

    object_points[:, 1] = row_indices.ravel() * square_size_mm

    return object_points


def orient_board_corners(
    gray_image: np.ndarray,
    corners: np.ndarray,
    board_inner: tuple[int, int],
    *,
    min_contrast: float = 12.0,
) -> np.ndarray:
    """Normalize corner ordering using checkerboard intensities.

    Parameters
    ----------
    gray_image : np.ndarray
        Grayscale image with shape (H, W) and intensity
        values in the range [0, 255].
    corners : np.ndarray
        Ordered image points with shape (N, 2).
    board_inner : tuple[int, int]
        Number of inner corners as (columns, rows).
    min_contrast : float
        Minimum required intensity difference between
        even and odd checkerboard cells.

    Returns
    -------
    np.ndarray
        Orientation-normalized image points with shape
        (N, 2) and dtype float32.

    Raises
    ------
    ValueError
        If the input or checkerboard configuration is invalid.
    BoardOrientationError
        If the sampling coordinates are invalid or the
        checkerboard contrast is insufficient.

    Notes
    -----
    Assumes the detected corner order is correct up to
    a 180-degree reversal.

    One checkerboard dimension must be even and the other
    odd so that reversing the corner order exchanges the
    even and odd cell colors.
    """
    columns, rows = board_inner

    if columns < 3 or rows < 3:
        raise ValueError("Invalid checkerboard dimensions.")

    if columns % 2 == rows % 2:
        raise ValueError("Checkerboard orientation is ambiguous.")

    if not np.isfinite(min_contrast) or not 0 < min_contrast < 255:
        raise ValueError("Invalid contrast threshold.")

    if gray_image.ndim != 2:
        raise ValueError("Expected a grayscale image.")

    corners = np.asarray(corners, dtype=np.float32)

    if corners.shape != (columns * rows, 2):
        raise ValueError("Unexpected corner array shape.")

    if not np.all(np.isfinite(corners)):
        raise BoardOrientationError("Non-finite corner coordinates.")

    corner_grid = corners.reshape(rows, columns, 2)

    # Adjacent corners define each internal checkerboard cell.
    p00 = corner_grid[:-1, :-1]
    p10 = corner_grid[:-1, 1:]
    p01 = corner_grid[1:, :-1]
    p11 = corner_grid[1:, 1:]

    # The corner mean provides an interior sampling position
    # without requiring an additional homography.
    cell_centers = (p00 + p10 + p01 + p11) / 4.0

    u = cell_centers[..., 0]
    v = cell_centers[..., 1]

    cell_intensities, valid_mask = bilinear(gray_image, u, v)

    if not np.all(valid_mask):
        raise BoardOrientationError("Invalid checkerboard sampling coordinates.")

    row_indices, columns_indices = np.indices((rows - 1, columns - 1))

    even_mask = (row_indices + columns_indices) % 2 == 0
    odd_mask = ~even_mask

    mean_even = float(np.mean(cell_intensities[even_mask]))
    mean_odd = float(np.mean(cell_intensities[odd_mask]))

    contrast = abs(mean_even - mean_odd)

    # Reject unreliable orientation estimates instead of
    # assigning potentially inconsistent physical point Ids.
    if not np.isfinite(contrast) or contrast < min_contrast:
        raise BoardOrientationError(f"Insufficient contrast: {contrast:.3f}")

    # Adopt the convention that even-indexed cells are dark.
    if mean_even > mean_odd:
        corners = corners[::-1]

    return np.ascontiguousarray(corners, dtype=np.float32)


def detect_board(
    image: np.ndarray,
    board_inner: tuple[int, int],
    *,
    min_contrast: float,
    refine_subpixel: bool = True,
) -> np.ndarray | None:
    """Detect ordered checkerboard image points.

    Parameters
    ----------
    image : np.ndarray
        RGB image with shape (H, W, 3) and dtype uint8.
    board_inner : tuple[int, int]
        Number of inner corners as (columns, rows).
    min_contrast : float
        Minimum contrast required for orientation estimation.
    refine_subpixel : bool, optional
        Whether to apply additional cornerSubPix refinement.

    Returns
    -------
    np.ndarray or None
        Ordered image points with shape (N, 2) and dtype float32, or None if detection fails.

    Raises
    ------
    ValueError
        If the image or checkerboard configuration is invalid.
    BoardOrientationError
        If the detected corner order cannot be normalized.

    Notes
    -----
    The original image resolution is preserved throughout the detection process.
    """
    columns, rows = board_inner

    if columns < 3 or rows < 3:
        raise ValueError("Invalid checkerboard dimensions.")

    if columns % 2 == rows % 2:
        raise ValueError("Checkerboard orientation is ambiguous.")

    if not np.isfinite(min_contrast) or not 0 < min_contrast < 255:
        raise ValueError("Invalid contrast threshold.")

    if image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Expected a non-empty uint8 image.")

    gray_image = rgb_to_gray(image)

    gray_uint8 = np.ascontiguousarray(np.clip(np.rint(gray_image), 0, 255).astype(np.uint8))

    # Improve detection robustness without explicitly resizing the input image.
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE

    found, corners = cv2.findChessboardCornersSB(gray_uint8, board_inner, flags=flags)

    if not found or corners is None:
        return None

    if corners.size != columns * rows * 2:
        return None

    # The SB detector already returns subpixel coordinates.
    # Keep additional reflement optional for comparison.
    if refine_subpixel:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)

        corners = cv2.cornerSubPix(
            gray_uint8, corners, winSize=(5, 5), zeroZone=(-1, -1), criteria=criteria
        )

    corners = corners.reshape(-1, 2)

    return orient_board_corners(
        gray_image,
        corners,
        board_inner,
        min_contrast=min_contrast,
    )
