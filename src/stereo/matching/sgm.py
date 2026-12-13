"""Four-direction semi-global matching with Hirschmüller's normalized recurrence."""

from pathlib import Path

import numpy as np
from numba import njit

from .cost import INVALID


@njit(cache=True)
def _advance(local, previous, p1, p2, output):
    """Advance one path; an unsupported predecessor starts a fresh path."""
    minimum = previous.min()
    for k in range(len(local)):
        if local[k] == INVALID or minimum == INVALID:
            output[k] = local[k]
            continue
        penalty = min(previous[k] - minimum, p2)
        if k > 0:
            penalty = min(penalty, previous[k - 1] - minimum + p1)
        if k + 1 < len(local):
            penalty = min(penalty, previous[k + 1] - minimum + p1)
        output[k] = local[k] + penalty


@njit(cache=True)
def _vertical_and_horizontal(costs, summed, p1, p2, reverse):
    height, width, count = costs.shape
    vertical = np.zeros((width, count), np.int32)
    horizontal = np.zeros(count, np.int32)
    current = np.empty(count, np.int32)
    labels = np.full((height, width), -1, np.int32)
    for i in range(height):
        y = height - 1 - i if reverse else i
        for x in range(width):
            _advance(costs[y, x], vertical[x], p1, p2, current)
            vertical[x] = current
            if reverse:
                best = np.int64(4) * INVALID
                for k in range(count):
                    score = np.int64(summed[y, x, k]) + current[k]
                    if costs[y, x, k] != INVALID and score < best:
                        best = score
                        labels[y, x] = k
            else:
                # Invalid labels never enter WTA; zero them to avoid integer overflow.
                for k in range(count):
                    summed[y, x, k] = current[k] if current[k] != INVALID else 0
        if reverse:
            continue
        for direction in (1, -1):
            horizontal[:] = 0
            for j in range(width):
                x = j if direction == 1 else width - 1 - j
                _advance(costs[y, x], horizontal, p1, p2, current)
                horizontal[:] = current
                for k in range(count):
                    if current[k] != INVALID:
                        summed[y, x, k] += current[k]
    return labels


def sgm_labels(costs: np.ndarray, p1: int, p2: int, scratch: Path) -> np.ndarray:
    """Aggregate left/right/up/down paths across the full grid with disk-backed sums."""
    if not 0 <= p1 < p2 <= 10_000_000:
        raise ValueError(
            "Expected 0 <= P1 < P2 <= 10,000,000 in squared intensity units."
        )
    summed = np.memmap(scratch, mode="w+", dtype=np.int32, shape=costs.shape)
    _vertical_and_horizontal(costs, summed, p1, p2, False)
    return _vertical_and_horizontal(costs, summed, p1, p2, True)
