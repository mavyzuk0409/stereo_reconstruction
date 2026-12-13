"""Metric Potts stereo energy and whole-image alpha-expansion moves."""

import numpy as np
from numba import njit

from .cost import INVALID
from .maxflow import minimum_cut
from .ssd import best_labels

# Fixed states have no flow node. Nonnegative indices identify free nodes.
KEEP = -1
SWITCH = -2
DY = (0, 0, 1, -1)
DX = (1, -1, 0, 0)


@njit(cache=True)
def smoothness_weights(gray, labels, strength):
    """Right and down Potts weights, rounded once to integer SSD units."""
    height, width = labels.shape
    weights = np.zeros((height, width, 2), np.int32)
    for y in range(height):
        for x in range(width):
            if labels[y, x] < 0:
                continue
            for axis in range(2):
                ny, nx = y + axis, x + 1 - axis
                if ny < height and nx < width and labels[ny, nx] >= 0:
                    contrast = abs(np.int32(gray[y, x]) - np.int32(gray[ny, nx]))
                    weights[y, x, axis] = round(strength * 16.0 / (16.0 + contrast))
    return weights


@njit(cache=True)
def energy(costs, labels, weights):
    """Sum one data term per supported pixel and each Potts edge once."""
    height, width = labels.shape
    total = np.int64(0)
    for y in range(height):
        for x in range(width):
            old = labels[y, x]
            if old >= 0:
                total += costs[y, x, old]
                if x + 1 < width and old != labels[y, x + 1]:
                    total += weights[y, x, 0]
                if y + 1 < height and old != labels[y + 1, x]:
                    total += weights[y, x, 1]
    return total


@njit(cache=True)
def expansion_move(costs, labels, weights, alpha):
    """Solve the keep/switch subproblem exactly, pruning only provably fixed states."""
    height, width = labels.shape
    index = np.full((height, width), KEEP, np.int32)
    count = 0
    for y in range(height):
        for x in range(width):
            old = labels[y, x]
            if old < 0 or old == alpha or costs[y, x, alpha] == INVALID:
                continue
            bound = weights[y, x, 0] + weights[y, x, 1]
            if x > 0:
                bound += weights[y, x - 1, 0]
            if y > 0:
                bound += weights[y - 1, x, 1]
            delta = costs[y, x, alpha] - costs[y, x, old]
            if delta >= bound:
                continue
            if delta <= -bound:
                index[y, x] = SWITCH
            else:
                index[y, x] = count
                count += 1

    neighbors = np.full((count, 4), -1, np.int32)
    capacity = np.zeros((count, 4), np.int32)
    balance = np.zeros(count, np.int64)
    for y in range(height):
        for x in range(width):
            node = index[y, x]
            if node < 0:
                continue
            old = labels[y, x]
            delta = costs[y, x, alpha] - costs[y, x, old]
            for edge in range(4):
                ny, nx = y + DY[edge], x + DX[edge]
                if not (0 <= ny < height and 0 <= nx < width):
                    continue
                weight = weights[min(y, ny), min(x, nx), edge // 2]
                if weight == 0:
                    continue
                other = index[ny, nx]
                other_label = labels[ny, nx]
                if other < 0:
                    fixed = alpha if other == SWITCH else other_label
                    delta += weight * (int(alpha != fixed) - int(old != fixed))
                else:
                    # For two free nodes neither old label is alpha. The
                    # pair table (keep/keep, keep/switch, switch/keep,
                    # switch/switch) is (E00, w, w, 0). Use one directed
                    # arc p->q plus unary increments -w and w-E00.
                    neighbors[node, edge] = other
                    e00 = weight * int(old != other_label)
                    if edge % 2 == 0:
                        delta -= weight
                        capacity[node, edge] = 2 * weight - e00
                    else:
                        delta += weight - e00
            # Source side means switch. Positive supply favours switching.
            balance[node] = -delta
    _, source_side = minimum_cut(neighbors, capacity, balance)
    for y in range(height):
        for x in range(width):
            node = index[y, x]
            if node == SWITCH or (node >= 0 and source_side[node]):
                labels[y, x] = alpha


def graphcut_labels(
    costs: np.ndarray, gray: np.ndarray, strength: int, max_sweeps: int
) -> tuple[np.ndarray, list[int]]:
    """Optimize the full four-connected grid and record energy after every sweep."""
    if not 0 <= strength <= 10_000_000 or max_sweeps < 1:
        raise ValueError("Invalid Potts weight or expansion sweep limit.")
    labels = best_labels(costs)
    weights = smoothness_weights(gray, labels, strength)
    history = [int(energy(costs, labels, weights))]
    for _ in range(max_sweeps):
        for alpha in range(costs.shape[-1]):
            expansion_move(costs, labels, weights, alpha)
        history.append(int(energy(costs, labels, weights)))
        if history[-1] > history[-2]:
            raise ArithmeticError("An expansion sweep increased the stereo energy.")
        if history[-1] == history[-2]:
            break
    return labels, history
