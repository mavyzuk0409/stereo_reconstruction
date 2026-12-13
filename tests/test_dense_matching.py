"""Check dense matching against direct sums, path enumeration and exact cuts."""

from itertools import product

import numpy as np
import pytest

from stereo.image_processing import integral_image, window_sums
from stereo.matching.consistency import consistent_disparity
from stereo.matching.cost import INVALID, build_cost_volume
from stereo.matching.graphcut import (
    energy,
    expansion_move,
    graphcut_labels,
    smoothness_weights,
)
from stereo.matching.maxflow import minimum_cut
from stereo.matching.sgm import sgm_labels
from stereo.matching.ssd import best_labels


@pytest.mark.parametrize("direction", [1, -1])
def test_ssd_from_captured_pixels(real_gray, tmp_path, direction):
    # Select two different patches without resampling or fabricating pixels.
    left = np.rint(real_gray[501:510, 700:714]).astype(np.uint8)
    right = np.rint(real_gray[501:510, 702:716]).astype(np.uint8)
    valid = np.ones_like(left, dtype=bool)
    right_valid = valid.copy()
    right_valid[3, 8] = False
    costs = build_cost_volume(
        left, right, valid, right_valid, (1, 3), 3, direction, tmp_path / "costs"
    )
    expected = np.full(costs.shape, INVALID, np.int32)
    for v, u, k in np.ndindex(costs.shape):
        target = u - direction * (k + 1)
        if not (
            1 <= v < len(left) - 1
            and 1 <= u < left.shape[1] - 1
            and 1 <= target < right.shape[1] - 1
        ):
            continue
        region = np.s_[v - 1 : v + 2, target - 1 : target + 2]
        if right_valid[region].all():
            delta = left[v - 1 : v + 2, u - 1 : u + 2].astype(int) - right[region]
            expected[v, u, k] = np.sum(delta**2)
    np.testing.assert_array_equal(costs, expected)
    np.testing.assert_array_equal(
        window_sums(integral_image(left), 3)[0, 0], left[:3, :3].sum()
    )


def test_four_sgm_paths_against_scalar_recurrence(tmp_path):
    # Numeric unary costs (not image samples), including a gap in a scanline.
    rng = np.random.default_rng(518)
    costs = rng.integers(1, 19, size=(3, 5, 4), dtype=np.int32)
    costs[1, 1] = INVALID
    costs[2, 2, 1] = INVALID
    total = np.zeros(costs.shape)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        paths = np.full(costs.shape, np.inf)
        for y in range(2, -1, -1) if dy < 0 else range(3):
            for x in range(4, -1, -1) if dx < 0 else range(5):
                prev_y, prev_x = y - dy, x - dx
                previous = np.zeros(4)
                if (
                    0 <= prev_y < 3
                    and 0 <= prev_x < 5
                    and np.isfinite(paths[prev_y, prev_x]).any()
                ):
                    previous = paths[prev_y, prev_x]
                for d in range(4):
                    if costs[y, x, d] < INVALID:
                        paths[y, x, d] = (
                            costs[y, x, d]
                            + min(
                                previous[k]
                                + (0 if k == d else 3 if abs(k - d) == 1 else 8)
                                for k in range(4)
                            )
                            - previous.min()
                        )
        total += paths
    expected = total.argmin(axis=-1)
    expected[1, 1] = -1
    np.testing.assert_array_equal(sgm_labels(costs, 3, 8, tmp_path / "sgm"), expected)


def test_flow_and_residual_cut():
    neighbors = np.array(
        [[1, -1, 2, -1], [-1, 0, 3, -1], [3, -1, -1, 0], [-1, 2, -1, 1]], np.int32
    )
    capacity = np.array(
        [[3, 0, 2, 0], [0, 0, 2, 0], [3, 0, 0, 0], [0, 0, 0, 0]], np.int32
    )
    flow, source = minimum_cut(neighbors, capacity, np.array([8, 0, 0, -8], np.int32))
    assert flow == 4
    np.testing.assert_array_equal(source, [True, True, False, False])


def potts_cost(costs, labels, weights):
    total = 0
    for y, x in np.ndindex(labels.shape):
        d = labels[y, x]
        if d < 0:
            continue
        total += int(costs[y, x, d])
        for axis, (dy, dx) in enumerate(((0, 1), (1, 0))):
            if (
                y + dy < len(labels)
                and x + dx < labels.shape[1]
                and labels[y + dy, x + dx] != d
            ):
                total += int(weights[y, x, axis])
    return total


def test_expansion_matches_every_binary_assignment(real_gray):
    rng = np.random.default_rng(3403)
    luminance = np.rint(real_gray[250:252, 710:713]).astype(np.uint8)
    for _ in range(12):
        costs = rng.integers(0, 20, size=(2, 3, 3), dtype=np.int32)
        costs[0, 1] = INVALID
        costs[1, 0, 2] = INVALID
        initial = best_labels(costs)
        weights = smoothness_weights(luminance, initial, 7)
        np.testing.assert_equal(
            energy(costs, initial, weights), potts_cost(costs, initial, weights)
        )
        for alpha in range(3):
            trial = initial.copy()
            eligible = (initial >= 0) & (costs[:, :, alpha] != INVALID)
            optimum = min(
                potts_cost(
                    costs,
                    np.where(
                        eligible & np.reshape(bits, initial.shape), alpha, initial
                    ),
                    weights,
                )
                for bits in product([False, True], repeat=initial.size)
            )
            expansion_move(costs, trial, weights, alpha)
            assert potts_cost(costs, trial, weights) == optimum
        final, history = graphcut_labels(costs, luminance, 7, 3)
        assert history[-1] == potts_cost(costs, final, weights)
        assert np.all(np.diff(history) <= 0)


def test_consistency_checks_sign_boundaries_and_occlusion():
    left = np.array([[1, 1, 2, 1, 2, 2]], dtype=float)
    right = np.array([[1, 1, 2, np.nan, 1, 1]])
    expected = np.array([[np.nan, 1, np.nan, np.nan, 2, np.nan]])
    np.testing.assert_equal(consistent_disparity(left, right, 0), expected)
