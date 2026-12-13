"""Check dense matching against direct sums, path enumeration and exact cuts."""

from itertools import product

import numpy as np
import pytest

from stereo.matching.consistency import consistent_disparity
from stereo.matching.cost import INVALID, build_cost_volume
from stereo.matching.disparity_range import disparity_range
from stereo.matching.graphcut import (
    _move_graph,
    _move_nodes,
    energy,
    expansion_move,
    graphcut_labels,
    smoothness_weights,
)
from stereo.matching.maxflow import minimum_cut
from stereo.matching.sgm import _advance, sgm_labels
from stereo.matching.ssd import best_labels, disparity_pixels, stereo_ssd


def test_depth_limits_include_both_endpoints_and_respect_image_width():
    # For fx b = 120, depths 12 to 30 mm correspond to 10 down to 4 px.
    assert disparity_range(120.0, (12.0, 30.0), 20) == (4, 10)
    assert disparity_range(120.0, (1.0, 200.0), 8) == (1, 7)
    with pytest.raises(ValueError, match="no observable"):
        disparity_range(120.0, (13.0, 13.2), 20)


def test_single_disparity_at_a_rounded_depth_endpoint():
    # 1000 / (1000 / 15) rounds just below 15 in float64.
    depth = 1000.0 / 15
    assert disparity_range(1000.0, (depth, depth), 20) == (15, 15)
    assert disparity_range(1000.0, (np.nextafter(depth, np.inf), 100.0), 20) == (10, 14)
    assert disparity_range(1000.0, (50.0, np.nextafter(depth, 0)), 21) == (16, 20)


@pytest.mark.parametrize(
    "scale, depths",
    [(0, (1, 2)), (np.inf, (1, 2)), (1, (0, 1)), (1, (2, 1)), (1, (1, np.nan))],
)
def test_invalid_depth_range(scale, depths):
    with pytest.raises(ValueError):
        disparity_range(scale, depths, 20)


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize(
    "window, valid_value", [(1, True), (5, True), (5, np.uint8(255))]
)
def test_ssd_matches_direct_sums_across_strips(
    real_gray, tmp_path, direction, window, valid_value
):
    """Check both searches across the 64-row boundary and the last partial strip."""
    left = np.rint(real_gray[501:572, 700:712]).astype(np.uint8)
    right = np.rint(real_gray[501:572, 702:714]).astype(np.uint8)
    # The same support rule must apply to boolean and 0/255 masks.
    left_valid = np.full(left.shape, valid_value)
    right_valid = np.full(right.shape, valid_value)
    left_valid[12, 7] = False
    right_valid[65, 4] = 0
    if direction == 1:
        reference, target = left, right
        ref_valid, target_valid = left_valid, right_valid
    else:
        reference, target = right, left
        ref_valid, target_valid = right_valid, left_valid

    costs = build_cost_volume(
        reference,
        target,
        ref_valid,
        target_valid,
        (2, 9),
        window,
        direction,
        tmp_path / "costs",
    )
    height, width = reference.shape
    expected = np.full((height, width, 8), INVALID, dtype=np.int32)
    radius = window // 2
    for v, u, k in np.ndindex(expected.shape):
        d = 2 + k
        other = u - d if direction == 1 else u + d
        if not radius <= v < height - radius:
            continue
        if min(u, other) < radius or max(u, other) >= width - radius:
            continue
        rows = slice(v - radius, v + radius + 1)
        ref = (rows, slice(u - radius, u + radius + 1))
        match = (rows, slice(other - radius, other + radius + 1))
        if ref_valid[ref].all() and target_valid[match].all():
            delta = reference[ref].astype(np.int64) - target[match]
            expected[v, u, k] = np.sum(delta**2)
    np.testing.assert_array_equal(costs, expected, strict=True)
    # The streamed bidirectional search must minimize the same direct sums.
    dl, dr = stereo_ssd(left, right, left_valid, right_valid, (2, 9), window)
    direct = (np.argmin(expected, axis=2) + 2).astype(np.float32)
    direct[expected.min(axis=2) == INVALID] = np.nan
    np.testing.assert_array_equal(dl if direction == 1 else dr, direct, strict=True)


def test_largest_window_on_real_dark_and_bright_regions(real_gray, tmp_path):
    """One 63 × 63 window fits at d = 1 and none at d = 2."""
    dark = np.rint(real_gray[3640:3703, 980:1044]).astype(np.uint8)
    bright = np.rint(real_gray[700:763, 3080:3144]).astype(np.uint8)
    valid = np.ones_like(dark, dtype=bool)
    costs = build_cost_volume(
        dark, bright, valid, valid, (1, 2), 63, 1, tmp_path / "costs"
    )
    delta = dark[:, 1:].astype(np.int64) - bright[:, :-1]
    assert np.count_nonzero(costs != INVALID) == 1
    assert costs[31, 32, 0] == np.sum(delta**2)
    assert 63**2 * 255**2 < INVALID <= np.iinfo(np.int32).max
    dl, dr = stereo_ssd(dark, bright, valid, valid, (1, 2), 63)
    assert np.isfinite(dl).sum() == np.isfinite(dr).sum() == 1
    assert dl[31, 32] == dr[31, 31] == 1
    valid[:] = False
    for result in stereo_ssd(dark, bright, valid, valid, (1, 2), 63):
        assert np.isnan(result).all()


@pytest.mark.parametrize(
    "limits, window, direction",
    [((0, 2), 3, 1), ((3, 2), 3, 1), ((1, 9), 3, 1), ((1, 2), 2, 1), ((1, 2), 3, 0)],
)
def test_invalid_search_does_not_create_volume(
    real_gray, tmp_path, limits, window, direction
):
    patch = np.rint(real_gray[501:510, 700:709]).astype(np.uint8)
    valid = np.ones_like(patch, dtype=bool)
    path = tmp_path / "costs"
    with pytest.raises(ValueError):
        build_cost_volume(patch, patch, valid, valid, limits, window, direction, path)
    assert not path.exists()


def test_lowest_disparity_wins_ties_and_label_zero_is_valid():
    costs = np.array(
        [[[4, 4, 6], [INVALID, 2, 2], [3, 8, 1], [INVALID] * 3]], dtype=np.int32
    )
    labels = best_labels(costs)
    np.testing.assert_array_equal(
        labels, np.array([[0, 1, 2, -1]], dtype=np.int32), strict=True
    )
    disparities = disparity_pixels(labels, minimum_px=8)
    expected = np.array([[8, 9, 10, np.nan]], dtype=np.float32)
    np.testing.assert_array_equal(disparities, expected, strict=True)


def _reference_path(line, p1, p2):
    """Minimize over all predecessor labels, including jumps of two pixels or more."""
    labels = np.arange(line.shape[1])
    gap = np.abs(labels[:, None] - labels[None, :])
    penalty = np.where(gap == 0, 0, np.where(gap == 1, p1, p2))
    path = np.empty(line.shape, dtype=np.float64)
    previous = np.zeros(len(labels))
    for i, local in enumerate(line):
        if np.isinf(previous).all():
            previous = np.zeros(len(labels))
        transitions = previous[:, None] + penalty
        path[i] = local + transitions.min(axis=0) - previous.min()
        path[i, local == INVALID] = np.inf
        previous = path[i]
    return path


def test_sgm_normalizes_each_step_and_restarts_after_a_gap():
    # From label 2, the minimum penalties are P2, P1, 0, P1, P2.
    previous = np.array([97, 100, 70, INVALID, 92], dtype=np.int32)
    local = np.array([10, 9, 5, 2, 4], dtype=np.int32)
    actual = np.empty_like(local)
    _advance(local, previous, 3, 8, actual)
    np.testing.assert_array_equal(actual, [18, 12, 5, 5, 12])

    # Missing support in the current window cannot be repaired by a path.
    local[2] = INVALID
    _advance(local, previous, 3, 8, actual)
    np.testing.assert_array_equal(actual, [18, 12, INVALID, 5, 12])
    previous.fill(INVALID)
    _advance(local, previous, 3, 8, actual)
    np.testing.assert_array_equal(actual, local)


def test_four_sgm_paths_against_all_transitions(tmp_path):
    """Sum independent scanlines on a nonsquare grid of numerical costs."""
    rng = np.random.default_rng(518)
    costs = rng.integers(0, 12, size=(7, 9, 5), dtype=np.int32)
    costs[2, 3:5] = INVALID
    costs[4:6, 6] = INVALID
    costs[3, 4, 1:4] = INVALID
    total = np.zeros(costs.shape, dtype=np.float64)
    for axis in (0, 1):
        lines = costs.swapaxes(0, axis)
        sums = total.swapaxes(0, axis)
        for line, score in zip(lines, sums, strict=True):
            score += _reference_path(line, 3, 8)
            score += _reference_path(line[::-1], 3, 8)[::-1]

    expected = total.argmin(axis=2).astype(np.int32)
    expected[np.isinf(total).all(axis=2)] = -1
    actual = sgm_labels(costs, 3, 8, tmp_path / "sgm")
    np.testing.assert_array_equal(actual, expected, strict=True)


def test_sgm_large_scores_and_ties(tmp_path):
    """Four valid path costs may sum to more than the invalid local cost."""
    largest = 63**2 * 255**2
    assert 4 * largest > INVALID
    costs = np.array([[[INVALID, largest, largest - 1, largest - 1]]], dtype=np.int32)
    labels = sgm_labels(costs, 0, 10_000_000, tmp_path / "sgm")
    np.testing.assert_array_equal(labels, [[2]])


def test_sgm_single_label_and_missing_support(tmp_path):
    costs = np.array([[[0], [INVALID], [5]]], dtype=np.int32)
    labels = sgm_labels(costs, 3, 8, tmp_path / "sgm")
    np.testing.assert_array_equal(labels, [[0, -1, 0]])


@pytest.mark.parametrize("p1, p2", [(-1, 8), (3, 3), (8, 3), (3, 10_000_001)])
def test_sgm_invalid_penalties(tmp_path, p1, p2):
    costs = np.array([[[1, 2]]], dtype=np.int32)
    with pytest.raises(ValueError, match="P1"):
        sgm_labels(costs, p1, p2, tmp_path / "sgm")


def test_sgm_does_not_truncate_fractional_penalties(tmp_path):
    costs = np.array([[[1, 2]]], dtype=np.int32)
    with pytest.raises(TypeError, match="integer"):
        sgm_labels(costs, 1.5, 8, tmp_path / "sgm")


def test_sgm_rejects_empty_label_axis_before_mapping(tmp_path):
    scratch = tmp_path / "sgm"
    with pytest.raises(ValueError, match="volume"):
        sgm_labels(np.empty((2, 3, 0), dtype=np.int32), 3, 8, scratch)
    assert not scratch.exists()


def _cut_cost(neighbors, capacity, balance, source):
    """Sum original terminal and directed capacities crossing a partition."""
    cost = 0
    for node, supply in enumerate(balance):
        if source[node]:
            cost += max(0, -int(supply))
            for other, weight in zip(neighbors[node], capacity[node], strict=True):
                if other >= 0 and not source[other]:
                    cost += int(weight)
        else:
            cost += max(0, int(supply))
    return cost


def test_max_flow_equals_smallest_cut():
    """Enumerate every partition of a square with asymmetric residual pairs."""
    neighbors = np.array(
        [[1, -1, 2, -1], [-1, 0, 3, -1], [3, -1, -1, 0], [-1, 2, -1, 1]], np.int32
    )
    rng = np.random.default_rng(3403)
    for _ in range(24):
        capacity = rng.integers(0, 9, size=neighbors.shape, dtype=np.int32)
        capacity[neighbors < 0] = 0
        balance = rng.integers(-10, 11, size=4, dtype=np.int64)
        cuts = {
            side: _cut_cost(neighbors, capacity, balance, side)
            for side in product((False, True), repeat=4)
        }
        residual = capacity.copy()
        excess = balance.copy()
        flow, source = minimum_cut(neighbors, residual, excess)
        assert flow == min(cuts.values()) == cuts[tuple(source)]
        assert np.all(residual >= 0)
        np.testing.assert_array_equal(
            excess, balance + (residual - capacity).sum(axis=1)
        )
        for node, edge in zip(*np.nonzero(neighbors >= 0), strict=True):
            other = neighbors[node, edge]
            assert residual[node, edge] + residual[other, edge ^ 1] == (
                capacity[node, edge] + capacity[other, edge ^ 1]
            )


def test_flow_exceeds_int32_and_keeps_free_components_on_source_side():
    neighbors = np.array(
        [[1, -1, -1, -1], [2, 0, -1, -1], [-1, 1, -1, -1], [-1] * 4], np.int32
    )
    capacity = np.zeros_like(neighbors)
    capacity[0, 0] = capacity[2, 1] = 1_500_000_000
    balance = np.array(
        [1_500_000_000, -3_000_000_000, 1_500_000_000, 0], dtype=np.int64
    )
    flow, source = minimum_cut(neighbors, capacity, balance)
    assert flow == 3_000_000_000
    assert source.all()


def test_residual_capacity_cannot_wrap():
    neighbors = np.array([[1, -1, -1, -1], [-1, 0, -1, -1]], np.int32)
    capacity = np.zeros_like(neighbors)
    capacity[0, 0] = 1
    capacity[1, 1] = np.iinfo(np.int32).max
    with pytest.raises(OverflowError, match="Reverse arc"):
        minimum_cut(neighbors, capacity, np.array([1, -1], np.int64))


def _potts_cost(costs, labels, weights):
    """Evaluate the data term and horizontal and vertical disagreements separately."""
    v, u = np.nonzero(labels >= 0)
    data = costs[v, u, labels[v, u]].sum(dtype=np.int64)
    horizontal = weights[:, :-1, 0] * (labels[:, :-1] != labels[:, 1:])
    vertical = weights[:-1, :, 1] * (labels[:-1] != labels[1:])
    return int(data + horizontal.sum() + vertical.sum())


def test_potts_weights_skip_unsupported_pixels(real_gray):
    gray = np.rint(real_gray[250:252, 710:713]).astype(np.uint8)
    labels = np.array([[0, -1, 1], [1, 2, 0]], dtype=np.int32)
    expected = np.zeros((2, 3, 2), dtype=np.int32)
    for v, u, axis in ((0, 0, 1), (0, 2, 1), (1, 0, 0), (1, 1, 0)):
        y, x = (v, u + 1) if axis == 0 else (v + 1, u)
        contrast = abs(int(gray[v, u]) - int(gray[y, x]))
        expected[v, u, axis] = round(16 * 16 / (16 + contrast))
    np.testing.assert_array_equal(
        smoothness_weights(gray, labels, 16), expected, strict=True
    )


def test_every_cut_encodes_the_same_energy_up_to_a_constant():
    """Cover equal and unequal old labels and both types of fixed neighbors."""
    labels = np.array([[0, 0, 1], [2, 1, 0]], dtype=np.int32)
    alpha = 2
    costs = np.zeros((2, 3, 3), dtype=np.int32)
    costs[1, 1, alpha] = INVALID  # Must keep.
    costs[1, 2, 0] = 40  # Must switch despite both incident edges.
    weights = np.array([[[5, 5], [5, 5], [0, 5]], [[5, 0], [5, 0], [0, 0]]], np.int32)
    index, count = _move_nodes(costs, labels, weights, alpha)
    assert count == 3
    neighbors, capacity, balance = _move_graph(
        costs, labels, weights, alpha, index, count
    )
    assert np.all(capacity >= 0)
    offsets = set()
    for side in product((False, True), repeat=count):
        trial = labels.copy()
        trial[1, 2] = alpha
        for node, switch in enumerate(side):
            if switch:
                trial[index == node] = alpha
        offsets.add(
            _potts_cost(costs, trial, weights)
            - _cut_cost(neighbors, capacity, balance, side)
        )
    assert len(offsets) == 1


def test_expansion_matches_every_binary_assignment(real_gray):
    rng = np.random.default_rng(3403)
    gray = np.rint(real_gray[250:252, 710:713]).astype(np.uint8)
    for _ in range(12):
        costs = rng.integers(0, 20, size=(2, 3, 3), dtype=np.int32)
        costs[0, 1] = INVALID
        costs[1, 0, 2] = INVALID
        labels = best_labels(costs)
        weights = smoothness_weights(gray, labels, 7)
        initial = _potts_cost(costs, labels, weights)
        assert energy(costs, labels, weights) == initial
        for alpha in range(3):
            eligible = (
                (labels >= 0) & (labels != alpha) & (costs[:, :, alpha] != INVALID)
            )
            old = labels.copy()
            energies = []
            for bits in product((False, True), repeat=int(eligible.sum())):
                trial = old.copy()
                trial[eligible] = np.where(bits, alpha, old[eligible])
                energies.append(_potts_cost(costs, trial, weights))
            expansion_move(costs, labels, weights, alpha)
            np.testing.assert_array_equal(labels[~eligible], old[~eligible])
            assert np.all((labels == old) | (labels == alpha))
            assert _potts_cost(costs, labels, weights) == min(energies)

        final, history = graphcut_labels(costs, gray, 7, 3)
        assert history[:2] == [initial, _potts_cost(costs, labels, weights)]
        assert history[-1] == _potts_cost(costs, final, weights)
        assert np.all(np.diff(history) <= 0)
        assert len(history) == 4 or history[-1] == history[-2]


def test_reverse_match_checks_the_same_row_and_rejects_occlusion():
    # u = 0 would wrap to the final column. Of u = 1 and 2, only the
    # disparity selected at right column 0 agrees on each scanline.
    left = np.array([[1, 1, 2, 1], [1, 1, 2, 1]], dtype=np.uint8)
    right = np.array([[1, 0, 1, 1], [2, 0, 2, 1]], dtype=np.uint8)
    expected = [[np.nan, 1, np.nan, 1], [np.nan, np.nan, 2, np.nan]]
    np.testing.assert_equal(consistent_disparity(left, right, 0), expected)


def test_consistency_rounds_only_the_lookup_and_includes_the_tolerance():
    left = np.array([[0, 0, 1.25, 1.75, 1.25]])
    right = np.array([[0, 1.5, 0, 1.51, 0]])
    expected = [[np.nan, np.nan, 1.25, 1.75, np.nan]]
    np.testing.assert_equal(consistent_disparity(left, right, 0.25), expected)

    # The signed difference is -1 even for unsigned inputs.
    actual = consistent_disparity(
        np.array([[0, 1]], np.uint8), np.array([[2, 0]], np.uint8), 1
    )
    np.testing.assert_equal(actual, [[np.nan, 1]])


def test_invalid_disparities_never_pass_or_produce_invalid_indices():
    left = np.array([[np.inf, -np.inf, np.nan, -1, 0, 1e30, 1, 1, 1, 1]])
    right = np.array([[1, 1, 1, 1, 1, np.nan, np.inf, 0, -1, 1]])
    with np.errstate(all="raise"):
        assert np.isnan(consistent_disparity(left, right, 2)).all()


def test_consistency_requires_aligned_maps_and_a_finite_nonnegative_tolerance():
    row = np.array([[0, 1]])
    for other in (row.T, row[0]):
        with pytest.raises(ValueError, match="shape"):
            consistent_disparity(row, other, 0)
    for tolerance in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match="tolerance"):
            consistent_disparity(row, row, tolerance)
