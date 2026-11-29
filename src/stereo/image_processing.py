"""Provite fundamental image-processing operations."""

import numpy as np


def rgb_to_gray(
    image: np.ndarray,
) -> np.ndarray:
    """Convert an RGB image to a grayscale image.

    Parameters
    ----------
    image : np.ndarray
        RGB image with shape (H, W, 3) and intensity
        values in the range [0, 255].

    Returns
    -------
    np.ndarray
        Grayscale image with shape (H, W) and dtype float32.

    Raises
    ------
    ValueError
        If the input is not a three-channel RGB image.

    Notes
    -----
    The conversion follows the luma components of Eq. (3.32)
    in Digital Image Processing, 2nd revised edition.
    """

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image.")

    # Preserve fractional intensities and avoid unsigned
    # integer arithmetic in subsequent image processing.
    image = image.astype(np.float32, copy=False)

    red = image[:, :, 0]
    green = image[:, :, 1]
    blue = image[:, :, 2]

    # uint8に変換しない．
    gray_image = 0.299 * red + 0.587 * green + 0.114 * blue

    return gray_image


def bilinear(
    image: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample an image using bilinear interpolation.

    Parameters
    ----------
    image : np.ndarray
        Grayscale or color image with shape (H, W) or (H, W, C).
    u : np.ndarray or float
        Horizontal sampling coordinates in pixels.
    v : np.ndarray or float
        Vertical sampling coordinates in pixels.

    Returns
    -------
    interpolated : np.ndarray
        Interpolated pixel values with dtype float32.
        Invalid sampling positions are filled with zero.
    valied_mask : np.ndarray
        Boolean mask indication finite sampling coordinates convertion: u for columns and v for rows.
    """
    if image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("Expected a non-empty grayscale or color image.")

    height, width = image.shape[:2]

    u, v = np.broadcast_arrays(np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64))

    # 2. Valid coordinates
    valid_mask = (
        np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
    )

    # Replace invalid coordinates before integer conversion
    # to prevent out-of-bounds array indexing.
    u = np.where(valid_mask, u, 0)
    v = np.where(valid_mask, v, 0)

    u0 = np.floor(u).astype(np.int64)
    v0 = np.floor(v).astype(np.int64)

    # Repeat boundary pixels when a sample lies exactly
    # on the last row or column.
    u1 = np.minimum(u0 + 1, width - 1)
    v1 = np.minimum(v0 + 1, height - 1)

    alpha = (u - u0).astype(np.float32)
    beta = (v - v0).astype(np.float32)

    # Apply the same geometric weights to every channel.
    if image.ndim == 3:
        alpha = alpha[..., None]
        beta = beta[..., None]

    pixel_00 = image[v0, u0].astype(np.float32)
    pixel_10 = image[v0, u1].astype(np.float32)
    pixel_01 = image[v1, u0].astype(np.float32)
    pixel_11 = image[v1, u1].astype(np.float32)

    # Four-neighbor weighted sum defined by Eq. (8.29).
    interpolated = (
        (1 - alpha) * (1 - beta) * pixel_00
        + alpha * (1 - beta) * pixel_10
        + (1 - alpha) * beta * pixel_01
        + alpha * beta * pixel_11
    )

    # Preserve the validity mask so that actual black pixels
    # can be distinguished from invalid sampling positions.
    if image.ndim == 3:
        interpolated = np.where(valid_mask[..., None], interpolated, 0.0)

    else:
        interpolated = np.where(valid_mask, interpolated, 0.0)

    return interpolated, valid_mask
