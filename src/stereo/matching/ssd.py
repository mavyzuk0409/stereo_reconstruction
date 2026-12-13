"""Minimize the local SSD of Eq. (15.40) and recover disparities in pixels."""

import numpy as np
from numba import njit, prange

from .cost import INVALID, validate_search


@njit(cache=True)
def best_labels(costs: np.ndarray) -> np.ndarray:
    """Select the lowest-cost valid label at each reference pixel.

    Parameters
    ----------
    costs : np.ndarray
        Int32 costs (H, W, D) in increasing disparity order.

    Returns
    -------
    np.ndarray
        Int32 labels (H, W). Ties select the smallest disparity.
        Pixels without a valid candidate receive -1.
    """
    height, width, count = costs.shape
    labels = np.empty((height, width), dtype=np.int32)
    for v in range(height):
        for u in range(width):
            best_cost = INVALID
            best_label = -1
            for k in range(count):
                cost = costs[v, u, k]
                if cost < best_cost:
                    best_cost = cost
                    best_label = k
            labels[v, u] = best_label
    return labels


def disparity_pixels(labels: np.ndarray, minimum_px: int) -> np.ndarray:
    """Convert label k to disparity d_min + k.

    Parameters
    ----------
    labels : np.ndarray
        Integer label map (H, W), with -1 for an invalid match.
    minimum_px : int
        Positive disparity in pixels represented by label zero.

    Returns
    -------
    np.ndarray
        Float32 disparities (H, W) in pixels, with NaN for invalid matches.
    """
    disparity = np.add(labels, minimum_px, dtype=np.float32)
    disparity[labels < 0] = np.nan
    return disparity


def stereo_ssd(
    left: np.ndarray,
    right: np.ndarray,
    left_valid: np.ndarray,
    right_valid: np.ndarray,
    limits: tuple[int, int],
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Minimize Eq. (15.40) for both views without a cost volume.

    Parameters
    ----------
    left, right : ndarray, shape (H, W)
        Rectified uint8 luminance images.
    left_valid, right_valid : ndarray, shape (H, W)
        Masks of usable samples in the same order.
    limits : tuple[int, int]
        Inclusive positive disparity interval in pixels.
    window : int
        Odd window side length in pixels, at most 63.

    Returns
    -------
    tuple of ndarray
        Left and right float32 disparities (H, W) in px, NaN without a match.

    Raises
    ------
    ValueError
        If the input images, masks, window or search limits are invalid.
    """
    validate_search(left, right, left_valid, right_valid, limits, window)
    return _scan_strips(left, right, left_valid, right_valid, limits, window)


@njit(cache=True, parallel=True)
def _scan_strips(left, right, left_valid, right_valid, limits, window):
    height, width = left.shape
    low, high = limits
    radius = window // 2
    dl = np.full((height, width), np.nan, np.float32)
    dr = np.full((height, width), np.nan, np.float32)
    # Each strip owns complete output rows and reads a halo on both sides.
    rows = 64
    for index in prange((height - window + rows) // rows):
        start = np.int64(index) * rows
        count = min(rows, height - window + 1 - start)
        best_left = np.full((count, width), INVALID, np.int32)
        best_right = np.full((count, width), INVALID, np.int32)
        ring = np.empty((window, width), np.int32)
        columns = np.empty(width, np.int64)
        for d in range(low, min(high, width - window) + 1):
            columns.fill(0)
            for y in range(count + window - 1):
                v = start + y
                slot = y % window
                # A missing sample makes the sum at least INVALID. Even
                # 63² such penalties fit in the int64 rolling sums.
                for x in range(width - d):
                    delta = np.int32(left[v, x + d]) - np.int32(right[v, x])
                    cost = (
                        delta * delta
                        if left_valid[v, x + d] and right_valid[v, x]
                        else INVALID
                    )
                    if y >= window:
                        columns[x] -= ring[slot, x]
                    ring[slot, x] = cost
                    columns[x] += cost
                if y < window - 1:
                    continue

                total = np.int64(0)
                row = y - window + 1
                for x in range(width - d):
                    total += columns[x]
                    if x >= window:
                        total -= columns[x - window]
                    if x < window - 1:
                        continue
                    # A single window pair has the same SSD in either
                    # direction. Strict comparison keeps the smallest d.
                    u = x - radius
                    if total < best_left[row, u + d]:
                        best_left[row, u + d] = total
                        dl[v - radius, u + d] = d
                    if total < best_right[row, u]:
                        best_right[row, u] = total
                        dr[v - radius, u] = d
    return dl, dr
