"""Pair known planar grid points with observed checkerboard corners.

See 『ディジタル画像処理 改訂第二版』, §15-2, Fig. 15.7. The dark-cell
convention below fixes the board origin for this unmarked target.
"""

import cv2
import numpy as np

from ..config import BOARD_MIN_CONTRAST
from ..image_processing import bilinear, rgb_to_gray


class BoardOrientationError(ValueError):
    """The detected grid cannot be assigned reliable physical point IDs."""


def board_object_points(
    board_inner: tuple[int, int], square_size_mm: float
) -> np.ndarray:
    """Place the first inner corner at the world origin on Z_w = 0.

    Parameters
    ----------
    board_inner : tuple[int, int]
        Inner corner counts (columns, rows).
    square_size_mm : float
        Distance between adjacent corners in millimetres.

    Returns
    -------
    np.ndarray
        Float32 points (columns * rows, 3) in mm. Row r, column c maps
        to index r * columns + c and world point (c * s, r * s, 0).

    Raises
    ------
    ValueError
        If either count is below two or the spacing is nonpositive or nonfinite.
    """
    columns, rows = board_inner
    if min(columns, rows) < 2:
        raise ValueError("A planar grid needs at least two rows and columns.")
    if not np.isfinite(square_size_mm) or square_size_mm <= 0:
        raise ValueError("Grid spacing must be finite and positive.")

    grid = np.zeros((rows, columns, 3), dtype=np.float32)
    grid[..., 0] = np.arange(columns) * square_size_mm
    grid[..., 1] = np.arange(rows)[:, None] * square_size_mm
    return grid.reshape(-1, 3)


def _check_orientation_settings(
    board_inner: tuple[int, int], min_contrast: float
) -> None:
    """Reject ambiguous targets before running the detector or sampling pixels."""
    columns, rows = board_inner
    if min(columns, rows) < 3:
        raise ValueError("Detection requires at least three rows and columns.")
    # A half-turn maps cell (r, c) to (rows - 2 - r, columns - 2 - c).
    # Its color parity flips exactly when rows + columns is odd.
    if (rows + columns) % 2 == 0:
        raise ValueError("Checkerboard orientation is ambiguous for equal parity.")
    if not 0 < min_contrast < 255:
        raise ValueError("The contrast threshold must lie strictly between 0 and 255.")


def _order_grid(gray: np.ndarray, grid: np.ndarray, min_contrast: float) -> np.ndarray:
    """Choose between the two row-major traversals using the observed cell colors."""
    height, width = gray.shape
    u, v = grid[..., 0], grid[..., 1]
    inside = (0 <= u) & (u <= width - 1) & (0 <= v) & (v <= height - 1)
    if not inside.all():
        raise BoardOrientationError("Non-finite or out-of-image corner coordinates.")

    # The vertex mean lies inside a convex cell. Under perspective it need
    # not coincide with the projection of the physical square's center.
    points = grid.astype(np.float64, copy=False)
    samples = (
        (points[:-1, :-1] + points[1:, 1:]) + (points[:-1, 1:] + points[1:, :-1])
    ) / 4
    # Every sample is a convex combination of in-bounds coordinates.
    intensities, _ = bilinear(gray, samples[..., 0], samples[..., 1])

    row, column = np.indices(intensities.shape)
    even = (row + column) % 2 == 0
    even_mean = intensities[even].mean(dtype=np.float64)
    odd_mean = intensities[~even].mean(dtype=np.float64)
    contrast = odd_mean - even_mean
    if not np.isfinite(contrast) or abs(contrast) < min_contrast:
        raise BoardOrientationError(
            f"Unreliable cell contrast: {abs(contrast):.3f}, required {min_contrast}."
        )

    # The internal cell at (0, 0) must be dark in both camera views.
    if contrast < 0:
        grid = grid[::-1, ::-1]
    return np.ascontiguousarray(grid.reshape(-1, 2), dtype=np.float32)


def orient_board_corners(
    gray_image: np.ndarray,
    corners: np.ndarray,
    board_inner: tuple[int, int],
    *,
    min_contrast: float = BOARD_MIN_CONTRAST,
) -> np.ndarray:
    """Assign a common physical origin to externally supplied detections.

    Parameters
    ----------
    gray_image : np.ndarray
        Luma image (H, W) in the range [0, 255].
    corners : np.ndarray
        Image positions (N, 2) in (u, v) pixels, already in grid order
        up to a possible 180-degree reversal.
    board_inner : tuple[int, int]
        Inner corner counts (columns, rows) with opposite parity.
    min_contrast : float
        Minimum absolute difference of the two mean cell intensities.

    Returns
    -------
    np.ndarray
        Contiguous float32 points (N, 2) ordered like board_object_points.

    Raises
    ------
    ValueError
        If the input shapes or orientation settings are invalid.
    BoardOrientationError
        If a corner is invalid or the cell contrast cannot establish the order.
    """
    _check_orientation_settings(board_inner, min_contrast)
    columns, rows = board_inner
    if gray_image.ndim != 2 or gray_image.size == 0:
        raise ValueError("Expected a non-empty grayscale image.")
    corners = np.asarray(corners)
    if corners.shape != (rows * columns, 2):
        raise ValueError(f"Expected {rows * columns} image points in (u, v) order.")

    grid = corners.reshape(rows, columns, 2)
    return _order_grid(gray_image, grid, min_contrast)


def detect_board(
    image: np.ndarray,
    board_inner: tuple[int, int],
    *,
    min_contrast: float,
    refine_subpixel: bool = True,
) -> np.ndarray | None:
    """Find and order all inner corners at the original image resolution.

    Parameters
    ----------
    image : np.ndarray
        Uint8 RGB image (H, W, 3).
    board_inner : tuple[int, int]
        Inner corner counts (columns, rows), each at least three, one odd
        and one even.
    min_contrast : float
        Required separation of mean cell intensities on the 0 to 255 scale.
    refine_subpixel : bool
        Apply cornerSubPix after the SB detector's own subpixel estimate.

    Returns
    -------
    np.ndarray or None
        Contiguous float32 (N, 2) pixel coordinates in board_object_points
        order, or None if the detector found no complete board.

    Raises
    ------
    ValueError
        If the input image or orientation settings are invalid.
    BoardOrientationError
        If detected points cannot be ordered reliably.
    RuntimeError
        If the detector reports success without the requested number of points.
    """
    _check_orientation_settings(board_inner, min_contrast)
    if image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Expected a non-empty uint8 image.")

    gray = rgb_to_gray(image)
    # Only OpenCV needs 8-bit samples. Keep fractional luma for cell contrast.
    gray_u8 = np.rint(gray).astype(np.uint8)
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
    found, corners = cv2.findChessboardCornersSB(gray_u8, board_inner, flags=flags)
    if not found:
        return None

    columns, rows = board_inner
    if corners is None or corners.size != 2 * rows * columns:
        raise RuntimeError(
            f"Expected {rows * columns} corners after successful detection."
        )

    if refine_subpixel:
        # An 11 x 11 search window, at most 50 iterations, tolerance 0.001 px.
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
        corners = cv2.cornerSubPix(
            gray_u8, corners, winSize=(5, 5), zeroZone=(-1, -1), criteria=criteria
        )

    grid = corners.reshape(rows, columns, 2)
    return _order_grid(gray, grid, min_contrast)
