"""Local winner-takes-all stereo matching, Eq. (15.40)."""

import numpy as np
from numba import njit

from .cost import INVALID


@njit(cache=True)
def best_labels(costs: np.ndarray) -> np.ndarray:
    """Return lowest-cost label indices, or -1 when no window has full support."""
    height, width, count = costs.shape
    labels = np.full((height, width), -1, np.int32)
    for y in range(height):
        for x in range(width):
            best = INVALID
            for k in range(count):
                if costs[y, x, k] < best:
                    best = costs[y, x, k]
                    labels[y, x] = k
    return labels


def disparity_pixels(labels: np.ndarray, minimum_px: int) -> np.ndarray:
    """Translate label indices into absolute positive disparity in pixels."""
    return np.where(labels >= 0, labels + minimum_px, np.nan).astype(np.float32)
