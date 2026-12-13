"""Window SSD on full-resolution rectified images, with strict mask support."""

from pathlib import Path

import numpy as np

from ..image_processing import integral_image, window_sums

# Larger than the maximum possible valid SSD (63² × 255²).
INVALID = 1_000_000_000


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
    """Build C(v,u,k) on disk. The target column is u - direction * (min_d + k)."""
    height, width = reference.shape
    low, high = limits
    if (
        target.shape != reference.shape
        or reference_valid.shape != reference.shape
        or target_valid.shape != reference.shape
        or direction not in (-1, 1)
        or min(low, high) < 1
        or high < low
        or high >= width
        or not 1 <= window <= min(63, height, width)
        or window % 2 != 1
    ):
        raise ValueError("Invalid cost volume geometry, search range or SSD window.")
    if reference.dtype != np.uint8 or target.dtype != np.uint8:
        raise ValueError("The integer SSD cost requires uint8 luminance.")
    radius = window // 2
    costs = np.memmap(
        path, mode="w+", dtype=np.int32, shape=(height, width, high - low + 1)
    )
    for top in range(0, height, 64):
        bottom = min(height, top + 64)
        block = costs[top:bottom]
        block[:] = INVALID
        first, stop = max(top, radius), min(bottom, height - radius)
        if stop <= first:
            continue
        rows = slice(first - radius, stop + radius)
        for k, disparity in enumerate(range(low, high + 1)):
            overlap = width - disparity
            if overlap < window:
                continue
            ref_start = disparity if direction == 1 else 0
            target_start = disparity - ref_start
            ref_cols = slice(ref_start, ref_start + overlap)
            target_cols = slice(target_start, target_start + overlap)
            delta = (
                reference[rows, ref_cols].astype(np.int32) - target[rows, target_cols]
            )
            mask = reference_valid[rows, ref_cols] & target_valid[rows, target_cols]
            if window == 1:
                block[first - top : stop - top, ref_cols, k] = np.where(
                    mask, delta * delta, INVALID
                )
                continue
            summed = window_sums(integral_image(delta * delta), window)
            support = window_sums(integral_image(mask.astype(np.uint8)), window)
            block[
                first - top : stop - top,
                ref_start + radius : ref_start + overlap - radius,
                k,
            ] = np.where(support == window**2, summed, INVALID)
    return costs
