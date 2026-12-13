"""Four-direction semi-global matching (『ディジタル画像処理 改訂第二版』, Fig. 15.17).

The recurrence and aggregation follow Hirschmüller (2008), Eqs. (13) and
(14), https://elib.dlr.de/55367/. Window SSD, constant penalties and the
four axial directions are choices for this experiment.
"""

from pathlib import Path

import numpy as np
from numba import njit

from .cost import INVALID


@njit(cache=True)
def _advance(local, previous, p1, p2, output):
    """Compute L_r(p, k) for one pixel from the previous path costs."""
    minimum = previous.min()
    if minimum == INVALID:
        # Image boundary or first pixel after a gap in the valid region.
        output[:] = local
        return

    # Eq. (13): same label, a one-pixel step, or any other label.
    for k in range(len(local)):
        if local[k] == INVALID:
            output[k] = INVALID
            continue
        best = min(previous[k], minimum + p2)
        if k > 0:
            best = min(best, previous[k - 1] + p1)
        if k + 1 < len(local):
            best = min(best, previous[k + 1] + p1)
        output[k] = local[k] + (best - minimum)


@njit(cache=True)
def _scan(costs, partial, p1, p2, labels=None):
    """Follow one row path and one column path in array traversal order.

    The first pass stores their sum. The opposite pass combines the other
    two directions with that sum and writes the winning labels directly.
    """
    height, width, count = costs.shape
    vertical = np.full((width, count), INVALID, dtype=np.int32)
    horizontal = np.empty(count, dtype=np.int32)
    row_cost = np.empty(count, dtype=np.int32)
    column_cost = np.empty(count, dtype=np.int32)

    for v in range(height):
        horizontal.fill(INVALID)
        for u in range(width):
            local = costs[v, u]
            _advance(local, horizontal, p1, p2, row_cost)
            _advance(local, vertical[u], p1, p2, column_cost)

            best_label = -1
            best_score = np.int64(4) * INVALID
            for k in range(count):
                horizontal[k] = row_cost[k]
                vertical[u, k] = column_cost[k]
                if local[k] == INVALID:
                    continue

                pair = row_cost[k] + column_cost[k]
                if labels is None:
                    partial[v, u, k] = pair
                else:
                    # Eq. (14): a valid four-path sum can exceed INVALID.
                    score = np.int64(partial[v, u, k]) + pair
                    if score < best_score:
                        best_score = score
                        best_label = k
            if labels is not None:
                labels[v, u] = best_label


def sgm_labels(costs: np.ndarray, p1: int, p2: int, scratch: Path) -> np.ndarray:
    """Minimize the sum of four normalized path costs at each pixel.

    Parameters
    ----------
    costs : np.ndarray
        Int32 SSD volume (H, W, D) in increasing disparity order. Missing
        candidates have cost INVALID. A fully invalid pixel breaks each path.
    p1, p2 : int
        Penalties in SSD units for a disparity change of one pixel and
        more than one pixel, respectively. The caller scales them by window area.
    scratch : Path
        File overwritten with two-direction partial sums, 4 H W D bytes.

    Returns
    -------
    np.ndarray
        Int32 labels (H, W). Ties favor the lowest label. Pixels without
        a valid disparity receive -1.

    Raises
    ------
    TypeError
        If either penalty is not an integer.
    ValueError
        If the volume is empty or malformed, or penalties are out of range.
    """
    if costs.ndim != 3 or not costs.size or costs.dtype != np.int32:
        raise ValueError("Expected a nonempty int32 cost volume (H, W, D).")
    # Fractional penalties would be truncated in the integer path buffers.
    if not isinstance(p1, (int, np.integer)) or not isinstance(p2, (int, np.integer)):
        raise TypeError("P1 and P2 must be integer SSD penalties.")
    if not 0 <= p1 < p2 <= 10_000_000:
        raise ValueError("Expected 0 <= P1 < P2 <= 10,000,000 in SSD units.")

    # L_r <= 63² × 255² + P2, so two valid paths fit in int32.
    partial = np.memmap(scratch, mode="w+", dtype=np.int32, shape=costs.shape)
    labels = np.empty(costs.shape[:2], dtype=np.int32)
    _scan(costs, partial, p1, p2)
    # Reverse only the spatial axes. These views preserve label order.
    _scan(costs[::-1, ::-1], partial[::-1, ::-1], p1, p2, labels[::-1, ::-1])
    return labels
