"""Check the lens model against hand calculations and measured corners."""

import cv2
import numpy as np
import pytest

from stereo.geometry.distortion import (
    _jacobian,
    distort_normalized_points,
    undistort_normalized_points,
)


@pytest.mark.parametrize(
    "coefficients, expected",
    [
        ([0.2, 0, 0, 0, 0], [0.315, -0.420]),
        ([0, 0.2, 0, 0, 0], [0.30375, -0.405]),
        ([0, 0, 0.1, 0, 0], [0.276, -0.343]),
        ([0, 0, 0, -0.1, 0], [0.257, -0.376]),
        ([0, 0, 0, 0, 0.2], [0.3009375, -0.40125]),
    ],
    ids=["k1", "k2", "p1", "p2", "k3"],
)
def test_each_lens_term(coefficients, expected):
    """At (0.3, -0.4), r² = 1/4 and 2xy = -0.24 distinguish all five terms."""
    ideal = np.array([0.3, -0.4])
    observed = np.array(expected)
    model = np.array(coefficients)
    np.testing.assert_allclose(
        distort_normalized_points(ideal, model), observed, rtol=0, atol=2e-16
    )
    # Invert the hand-calculated observation independently of the forward code.
    np.testing.assert_allclose(
        undistort_normalized_points(observed, model), ideal, rtol=0, atol=2e-12
    )


def test_jacobian_includes_radial_and_tangential_derivatives():
    """For r² = 1/4, g = 1.0375 and dg/d(r²) = 0.15."""
    coefficients = np.array([0.2, -0.4, 0.1, -0.05, 0.8])
    actual = _jacobian(np.array([[0.3, -0.4]]), coefficients)
    expected = [[[0.8945, 0.064], [0.064, 0.8155]]]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=4e-16)


@pytest.mark.parametrize(
    "transform", [distort_normalized_points, undistort_normalized_points]
)
def test_zero_distortion_preserves_pixel_grid_rays(transform):
    grid = np.array(
        [[[0, 0], [0.25, -0.5]], [[-0.5, 0.25], [0, 0.5]]], dtype=np.float32
    )
    np.testing.assert_array_equal(
        transform(grid, np.zeros(5)), grid.astype(np.float64), strict=True
    )
    assert transform(grid[:0], np.zeros(5)).shape == (0, 2, 2)


@pytest.mark.parametrize(
    "transform", [distort_normalized_points, undistort_normalized_points]
)
@pytest.mark.parametrize(
    "points, coefficients, reason",
    [
        (0.0, np.zeros(5), "shape"),
        ([[0, 0, 1]], np.zeros(5), "shape"),
        ([0, 0], np.zeros(4), "five"),
        ([np.nan, 0], np.zeros(5), "Non-finite"),
        ([0, 0], [0, 0, np.inf, 0, 0], "Non-finite"),
    ],
)
def test_invalid_lens_inputs(transform, points, coefficients, reason):
    with pytest.raises(ValueError, match=reason):
        transform(points, coefficients)


def test_singular_newton_system():
    """For k1 = -1 at (1, 0), the derivative in the y direction vanishes."""
    with pytest.raises(np.linalg.LinAlgError):
        undistort_normalized_points(np.array([1, 0]), np.array([-1, 0, 0, 0, 0]))


def test_newton_cycle_is_not_a_solution():
    """For x - x³/2 = 1, Newton alternates between x = 1 and x = 0."""
    with pytest.raises(ValueError, match="did not converge"):
        undistort_normalized_points(
            np.array([[0, 0], [1, 0]]), np.array([-0.5, 0, 0, 0, 0])
        )


@pytest.mark.integration
def test_undistorted_rays_reproject_to_measured_corners(
    calibration_data, intrinsic_result
):
    """Check the inverse with an independent forward projection in pixels."""
    _, observations, _, _ = calibration_data
    K, coefficients, *_ = intrinsic_result
    pixels = np.concatenate(observations, dtype=np.float64).reshape(-1, 2)
    focal_px = K.diagonal()[:2]
    measured = (pixels - K[:2, 2]) / focal_px
    ideal = undistort_normalized_points(measured, coefficients)
    rays = np.column_stack((ideal, np.ones(len(ideal))))
    projected, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, coefficients)
    # Convert the solver's componentwise residual bound to pixels and allow
    # for rounding in normalization and the independent projection.
    tolerance_px = max(focal_px) * 1e-12 + 8 * np.spacing(pixels.max())
    np.testing.assert_allclose(projected[:, 0, :], pixels, rtol=0, atol=tolerance_px)
