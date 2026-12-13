"""Test radial and tangential lens distortion."""

import numpy as np
import pytest

from stereo.geometry.distortion import distort_normalized_points


def test_zero_distortion_preserves_coordinates() -> None:
    """Verify the identity mapping when distortion is zero."""
    points = np.array(
        [
            [0.0, 0.0],
            [0.25, -0.5],
            [-0.75, 0.4],
        ],
        dtype=np.float64,
    )

    coefficients = np.zeros(5, dtype=np.float64)

    actual = distort_normalized_points(
        points,
        coefficients,
    )

    np.testing.assert_array_equal(actual, points)


def test_radial_and_tangential_distortion() -> None:
    """Verify distortion against an analytically derived value."""
    points = np.array([[0.5, 0.0]])

    coefficients = np.array([0.2, 0.0, 0.1, 0.05, 0.0])

    expected = np.array([[0.5625, 0.025]])

    actual = distort_normalized_points(
        points,
        coefficients,
    )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0.0,
        atol=1e-12,
    )


def test_higher_order_radial_distortion() -> None:
    """Verify the fourth- and sixth-order radial terms."""
    points = np.array([[0.5, 0.5]])

    coefficients = np.array([0.0, 0.2, 0.0, 0.0, 0.4])

    # r^2 = 0.5 and L(r) = 1 + 0.05 + 0.05 = 1.1.
    expected = np.array([[0.55, 0.55]])

    actual = distort_normalized_points(
        points,
        coefficients,
    )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0.0,
        atol=1e-12,
    )


def test_distortion_preserves_coordinate_shape() -> None:
    """Preserve the leading dimensions of coordinate arrays."""
    points = np.zeros((2, 3, 2), dtype=np.float64)
    coefficients = np.zeros(5, dtype=np.float64)

    actual = distort_normalized_points(
        points,
        coefficients,
    )

    assert actual.shape == points.shape


def test_invalid_distortion_coefficients() -> None:
    """Reject unsupported distortion coefficient counts."""
    points = np.array([[0.0, 0.0]])
    coefficients = np.zeros(4)

    with pytest.raises(ValueError, match="five"):
        distort_normalized_points(
            points,
            coefficients,
        )
