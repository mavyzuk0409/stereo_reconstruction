"""Minimize the local SSD of Eq. (15.40) and recover disparities in pixels."""

import numpy as np
from numba import njit

from .cost import INVALID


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
