"""Four-connected Potts stereo, 『ディジタル画像処理 改訂第二版』 Eq. (15.41).

Expansion moves follow Boykov, Veksler and Zabih (2001), §5. The binary
pair costs use the directed-edge construction of Kolmogorov and Zabih
(2004), §4. A source-side node switches to alpha.
"""

import numpy as np
from numba import njit

from .cost import INVALID
from .maxflow import minimum_cut
from .ssd import best_labels

# A nonnegative entry is a free node. Fixed pixels do not need flow storage.
KEEP = -1
SWITCH = -2
# Right, left, down, up. Opposite arcs differ only in the low bit.
DIRECTIONS = ((0, 1), (0, -1), (1, 0), (-1, 0))


@njit(cache=True)
def smoothness_weights(
    gray: np.ndarray, labels: np.ndarray, strength: int
) -> np.ndarray:
    """Compute contrast-dependent Potts weights for valid pixel pairs.

    Parameters
    ----------
    gray, labels : np.ndarray
        Uint8 reference luminance and integer labels (H, W), -1 if invalid.
    strength : int
        Penalty for unequal labels at zero luminance contrast.

    Returns
    -------
    np.ndarray
        Int32 weights (H, W, 2) for right and down edges. Missing edges
        have weight zero. The contrast scale of 16 is an experiment setting.
    """
    height, width = labels.shape
    weights = np.zeros((height, width, 2), dtype=np.int32)
    for v in range(height):
        for u in range(width):
            if labels[v, u] < 0:
                continue
            for axis, (dv, du) in enumerate(((0, 1), (1, 0))):
                y, x = v + dv, u + du
                if y < height and x < width and labels[y, x] >= 0:
                    contrast = abs(np.int32(gray[v, u]) - np.int32(gray[y, x]))
                    weights[v, u, axis] = round(strength * 16.0 / (16.0 + contrast))
    return weights


@njit(cache=True)
def energy(costs: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> int:
    """Evaluate Eq. (15.41) with a Potts penalty on each edge counted once.

    Parameters
    ----------
    costs, labels : np.ndarray
        Pixelwise squared differences (H, W, D) and labels (H, W).
    weights : np.ndarray
        Right and down penalties from smoothness_weights, zero on missing edges.

    Returns
    -------
    int
        Data plus smoothness cost over supported pixels, accumulated in int64.
    """
    height, width = labels.shape
    total = np.int64(0)
    for v in range(height):
        for u in range(width):
            label = labels[v, u]
            if label < 0:
                continue
            total += costs[v, u, label]
            if u + 1 < width and label != labels[v, u + 1]:
                total += weights[v, u, 0]
            if v + 1 < height and label != labels[v + 1, u]:
                total += weights[v, u, 1]
    return total


@njit(cache=True)
def _move_nodes(costs, labels, weights, alpha):
    """Index only pixels whose unary preference can be changed by neighbors."""
    height, width = labels.shape
    index = np.full((height, width), KEEP, dtype=np.int32)
    count = 0
    for v in range(height):
        for u in range(width):
            old = labels[v, u]
            if old < 0 or old == alpha or costs[v, u, alpha] == INVALID:
                continue

            # Changing a label can alter each incident Potts cost by at most w.
            bound = weights[v, u, 0] + weights[v, u, 1]
            if u > 0:
                bound += weights[v, u - 1, 0]
            if v > 0:
                bound += weights[v - 1, u, 1]
            delta = costs[v, u, alpha] - costs[v, u, old]
            if delta >= bound:
                continue
            if delta <= -bound:
                index[v, u] = SWITCH
            else:
                index[v, u] = count
                count += 1
    return index, count


@njit(cache=True)
def _move_graph(costs, labels, weights, alpha, index, count):
    """Encode the keep/switch energy up to a constant independent of the cut."""
    neighbors = np.full((count, 4), -1, dtype=np.int32)
    capacity = np.zeros((count, 4), dtype=np.int32)
    balance = np.zeros(count, dtype=np.int64)
    height, width = labels.shape
    for v in range(height):
        for u in range(width):
            node = index[v, u]
            if node < 0:
                continue

            # Signed terminal balance = cost of keeping - cost of switching.
            old = labels[v, u]
            balance[node] += costs[v, u, old] - costs[v, u, alpha]
            for edge, (dv, du) in enumerate(DIRECTIONS):
                y, x = v + dv, u + du
                if not (0 <= y < height and 0 <= x < width):
                    continue
                w = weights[min(v, y), min(u, x), edge // 2]
                if w == 0:
                    continue

                other = index[y, x]
                if other < 0:
                    fixed = alpha if other == SWITCH else labels[y, x]
                    balance[node] += w * (int(old != fixed) - int(alpha != fixed))
                elif edge % 2 == 0:
                    # Process a free pair once, to the right or down. Its
                    # (keep, switch) table is [[E00, w], [w, 0]]. The arc
                    # charges 2w - E00 only for (switch, keep).
                    e00 = w * int(old != labels[y, x])
                    neighbors[node, edge] = other
                    neighbors[other, edge ^ 1] = node
                    capacity[node, edge] = 2 * w - e00
                    balance[node] += w
                    balance[other] += e00 - w
    return neighbors, capacity, balance


@njit(cache=True)
def expansion_move(
    costs: np.ndarray, labels: np.ndarray, weights: np.ndarray, alpha: int
) -> None:
    """Minimize one binary expansion and update labels in place.

    Parameters
    ----------
    costs, labels, weights : np.ndarray
        Same grids as energy. Unsupported pixels retain label -1.
    alpha : int
        Candidate label index. A pixel may keep its current label or switch
        to alpha only where that candidate has a valid data cost.
    """
    index, count = _move_nodes(costs, labels, weights, alpha)
    neighbors, capacity, balance = _move_graph(
        costs, labels, weights, alpha, index, count
    )
    _, source_side = minimum_cut(neighbors, capacity, balance)
    height, width = labels.shape
    for v in range(height):
        for u in range(width):
            node = index[v, u]
            if node == SWITCH or (node >= 0 and source_side[node]):
                labels[v, u] = alpha


def graphcut_labels(
    costs: np.ndarray, gray: np.ndarray, strength: int, max_sweeps: int
) -> tuple[np.ndarray, list[int]]:
    """Approximate the multilabel minimum by successive alpha-expansions.

    Parameters
    ----------
    costs : np.ndarray
        Int32 single-pixel SSD volume (H, W, D) with INVALID for absent matches.
    gray : np.ndarray
        Reference uint8 luminance (H, W).
    strength : int
        Nonnegative Potts penalty at zero contrast, at most 10,000,000.
    max_sweeps : int
        Maximum number of passes over all labels in increasing order.

    Returns
    -------
    labels : np.ndarray
        Int32 label indices (H, W), -1 where no match is available.
    history : list of int
        Energy at initialization and after each complete sweep.

    Raises
    ------
    ValueError
        If the input grids, penalty or sweep limit are invalid.
    ArithmeticError
        If a sweep increases the energy.
    """
    if costs.ndim != 3 or not costs.size or costs.dtype != np.int32:
        raise ValueError("Expected a nonempty int32 cost volume (H, W, D).")
    if gray.shape != costs.shape[:2] or gray.dtype != np.uint8:
        raise ValueError("Expected uint8 luminance on the cost volume grid.")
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
