"""Image operations for stereo matching.

Equation numbers refer to 『ディジタル画像処理 改訂第二版』.
"""

import numpy as np


def rgb_to_gray(image: np.ndarray) -> np.ndarray:
    """Compute the luma signal Y in Eq. (3.32) from encoded RGB.

    Parameters
    ----------
    image : np.ndarray
        Encoded RGB values in [0, 255], shape (H, W, 3).

    Returns
    -------
    np.ndarray
        Unrounded float32 luma in the input scale, shape (H, W).

    Raises
    ------
    ValueError
        If the input does not have three RGB channels.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an RGB image.")

    # Accumulate Y = 0.299 R' + 0.587 G' + 0.114 B' without a float RGB copy.
    red, green, blue = np.moveaxis(image, -1, 0)
    luma = np.multiply(red, 0.299, dtype=np.float32)
    luma += np.multiply(green, 0.587, dtype=np.float32)
    luma += np.multiply(blue, 0.114, dtype=np.float32)
    return luma


def bilinear(
    image: np.ndarray, u: np.ndarray | float, v: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """Sample at horizontal u and vertical v using Eq. (8.29).

    Parameters
    ----------
    image : np.ndarray
        Grayscale (H, W) or color (H, W, C) pixels, indexed as image[v, u].
    u, v : np.ndarray or float
        Pixel coordinates broadcastable to a common shape S.

    Returns
    -------
    samples : np.ndarray
        Float32 values of shape S or S + (C,). Invalid positions contain zero.
    valid : np.ndarray
        Boolean mask of shape S. The last row and column are included.

    Raises
    ------
    ValueError
        If the image is empty or has neither two nor three dimensions.
    """
    if image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("Expected a non-empty grayscale or color image.")

    height, width = image.shape[:2]
    u, v = np.broadcast_arrays(
        np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
    )
    # The closed intervals also exclude NaN and infinity. Mask before indexing.
    valid = (0 <= u) & (u <= width - 1) & (0 <= v) & (v <= height - 1)
    u = np.where(valid, u, 0.0)
    v = np.where(valid, v, 0.0)

    # The remaining coordinates are nonnegative, so truncation gives floor.
    u0 = u.astype(np.intp)
    v0 = v.astype(np.intp)
    u1 = np.minimum(u0 + 1, width - 1)
    v1 = np.minimum(v0 + 1, height - 1)

    # Subtract in pixel-coordinate precision before converting the fractions.
    a = (u - u0).astype(np.float32)
    b = (v - v0).astype(np.float32)
    sample_mask = valid
    if image.ndim == 3:
        a = a[..., None]
        b = b[..., None]
        sample_mask = valid[..., None]

    # Limit float conversion to the four neighbors at each requested position.
    top_left = image[v0, u0].astype(np.float32, copy=False)
    top_right = image[v0, u1].astype(np.float32, copy=False)
    bottom_left = image[v1, u0].astype(np.float32, copy=False)
    bottom_right = image[v1, u1].astype(np.float32, copy=False)

    # Keep the summation order stable before the caller rounds to uint8.
    samples = (
        (1 - a) * (1 - b) * top_left
        + a * (1 - b) * top_right
        + (1 - a) * b * bottom_left
        + a * b * bottom_right
    )
    return np.where(sample_mask, samples, 0.0), valid


def integral_image(values: np.ndarray) -> np.ndarray:
    """Build a summed-area table for squared differences or support counts.

    Parameters
    ----------
    values : np.ndarray
        Integer array of shape (H, W). All cumulative sums must fit in int64.

    Returns
    -------
    np.ndarray
        Int64 table of shape (H + 1, W + 1). The entry at [v, u] sums
        values[:v, :u], so the first row and column are zero.

    Raises
    ------
    ValueError
        If values is not a two-dimensional integer array.
    """
    if values.ndim != 2 or not np.issubdtype(values.dtype, np.integer):
        raise ValueError("Expected a 2-D integer array.")

    height, width = values.shape
    table = np.zeros((height + 1, width + 1), dtype=np.int64)
    interior = table[1:, 1:]
    # Each squared difference can reach 255². Widen before the first sum.
    np.cumsum(values, axis=1, dtype=np.int64, out=interior)
    np.cumsum(interior, axis=0, out=interior)
    return table


def window_sums(table: np.ndarray, size: int) -> np.ndarray:
    """Sum complete square windows by inclusion and exclusion.

    Parameters
    ----------
    table : np.ndarray
        Padded int64 table returned by integral_image for an (H, W) array.
    size : int
        Window side length in pixels.

    Returns
    -------
    np.ndarray
        Int64 sums indexed by the top-left pixel of each window. For a
        fitting window the shape is (H - size + 1, W - size + 1).
        An axis with no complete window has length zero.

    Raises
    ------
    ValueError
        If size is not positive.
    """
    if size < 1:
        raise ValueError("Window size must be positive.")

    top_left = table[:-size, :-size]
    top_right = table[:-size, size:]
    bottom_left = table[size:, :-size]
    bottom_right = table[size:, size:]
    return (bottom_right - top_right) - (bottom_left - top_left)
