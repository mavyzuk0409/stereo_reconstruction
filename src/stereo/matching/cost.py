"""Window SSD for rectified images, 『ディジタル画像処理 改訂第二版』 Eq. (15.40)."""

from pathlib import Path

import numpy as np

from ..image_processing import integral_image, window_sums

# The largest supported SSD is 63² × 255² = 258,084,225, below this sentinel.
INVALID = 1_000_000_000


def _window_ssd(
    reference: np.ndarray, target: np.ndarray, valid: np.ndarray, window: int
) -> np.ndarray:
    """Sum squared differences over complete windows in two aligned strips."""
    # Widen before subtracting: a uint8 difference can be negative.
    squared = np.subtract(reference, target, dtype=np.int32)
    np.square(squared, out=squared)
    if window == 1:
        # The pixelwise graph-cut data term needs no integral image.
        squared[~valid] = INVALID
        return squared

    # Accumulate in int64. A single invalid pair invalidates the whole window.
    ssd = window_sums(integral_image(squared), window)
    support = window_sums(integral_image(valid.astype(np.uint8)), window)
    ssd[support != window**2] = INVALID
    return ssd


def validate_search(
    reference: np.ndarray,
    target: np.ndarray,
    reference_valid: np.ndarray,
    target_valid: np.ndarray,
    limits: tuple[int, int],
    window: int,
) -> None:
    """Check the common grid and search conditions of both SSD implementations.

    Raises
    ------
    ValueError
        If the masks and uint8 images are not aligned, the integer search
        interval is outside the image, or the window is unsupported.
    """
    if reference.ndim != 2 or any(
        a.shape != reference.shape for a in (target, reference_valid, target_valid)
    ):
        raise ValueError(
            "Expected two luminance images and masks on the same (H, W) grid."
        )
    if reference.dtype != np.uint8 or target.dtype != np.uint8:
        raise ValueError("The integer SSD cost requires uint8 luminance.")

    height, width = reference.shape
    low, high = limits
    if not 1 <= low <= high < width:
        raise ValueError("Invalid disparity range.")
    if not 1 <= window <= min(63, height, width) or window % 2 != 1:
        raise ValueError(
            "Expected an odd SSD window up to 63 pixels fitting the image."
        )


def build_cost_volume(
    reference: np.ndarray,
    target: np.ndarray,
    reference_valid: np.ndarray,
    target_valid: np.ndarray,
    limits: tuple[int, int],
    window: int,
    direction: int,
    path: Path,
) -> np.memmap:
    """Evaluate every disparity on the reference pixel grid.

    Parameters
    ----------
    reference, target : np.ndarray
        Rectified uint8 luminance images (H, W).
    reference_valid, target_valid : np.ndarray
        Aligned (H, W) masks. Nonzero entries indicate valid samples.
    limits : tuple[int, int]
        Inclusive positive integer disparity limits (d_min, d_max) in px.
    window : int
        Odd side length in pixels, at most 63.
    direction : int
        +1 for a left reference (target u - d), -1 for a right reference
        (target u + d). Both directions use positive disparities.
    path : Path
        Scratch file created or overwritten for this direction.

    Returns
    -------
    np.memmap
        Int32 array (H, W, d_max - d_min + 1). Entry [v, u, k] holds
        the SSD for d_min + k or INVALID if either window is incomplete.

    Raises
    ------
    ValueError
        If the input grids, luminance types or search parameters are invalid.
    """
    validate_search(reference, target, reference_valid, target_valid, limits, window)
    if direction not in (-1, 1):
        raise ValueError("Invalid search direction.")
    height, width = reference.shape
    low, high = limits

    costs = np.memmap(
        path, mode="w+", dtype=np.int32, shape=(height, width, high - low + 1)
    )
    radius = window // 2
    costs[:radius] = INVALID
    costs[height - radius :] = INVALID

    # Process 64 rows of window centers at a time. Read the extra rows on
    # both sides so a window crossing a strip boundary remains complete.
    strip_height = 64
    for top in range(radius, height - radius, strip_height):
        bottom = min(top + strip_height, height - radius)
        rows = slice(top - radius, bottom + radius)
        strip = costs[top:bottom]
        strip[:] = INVALID

        # Beyond width - window the overlap cannot contain a full window.
        for k, d in enumerate(range(low, min(high, width - window) + 1)):
            left = slice(d, width)
            right = slice(0, width - d)
            ref, match = (left, right) if direction == 1 else (right, left)
            valid = np.logical_and(
                reference_valid[rows, ref], target_valid[rows, match]
            )
            centers = slice(ref.start + radius, ref.stop - radius)
            strip[:, centers, k] = _window_ssd(
                reference[rows, ref], target[rows, match], valid, window
            )
    return costs
