"""Check image processing against independent calculations on captured pixels."""

import numpy as np
import pytest
from numpy.lib.stride_tricks import sliding_window_view

from stereo.image_processing import bilinear, integral_image, rgb_to_gray, window_sums


@pytest.fixture(scope="module")
def rgb_patch(real_rgb):
    """Use a nonsquare region so transposed coordinates are detectable."""
    return real_rgb[500:507, 700:711]


def test_luma_from_integer_coefficients(real_rgb):
    """Eq. (3.32) has an exact integer numerator for 8-bit input."""
    rgb = real_rgb[::101, ::103]
    expected = (rgb.astype(np.int32) @ [299, 587, 114]) / 1000
    actual = rgb_to_gray(rgb)

    assert actual.shape == expected.shape
    assert actual.dtype == np.float32
    # Coefficient conversion, multiplication and two additions round in float32.
    np.testing.assert_allclose(
        actual, expected, rtol=3 * np.finfo(np.float32).eps, atol=0
    )


def test_luma_requires_three_channels(real_rgb):
    with pytest.raises(ValueError, match="RGB"):
        rgb_to_gray(real_rgb[..., 0])
    with pytest.raises(ValueError, match="RGB"):
        rgb_to_gray(real_rgb[..., :2])


@pytest.mark.parametrize("color", [False, True])
def test_bilinear_weights(rgb_patch, color):
    """At offsets (1/5, 7/10), the four areas are (12, 3, 28, 7) / 50."""
    image = rgb_patch if color else rgb_patch[..., 0]
    # Window axes are (row, column), even when the image has a channel axis.
    patches = sliding_window_view(image, (2, 2), axis=(0, 1))
    expected = (patches * np.array([[12, 3], [28, 7]])).sum(axis=(-2, -1)) / 50

    u = np.arange(image.shape[1] - 1) + 0.2
    v = np.arange(image.shape[0] - 1)[:, None] + 0.7
    samples, valid = bilinear(image, u, v)

    assert valid.shape == expected.shape[:2]
    assert valid.dtype == np.bool_ and valid.all()
    assert samples.shape == expected.shape
    assert samples.dtype == np.float32
    # Fraction rounding, complements, two products and three additions.
    np.testing.assert_allclose(
        samples, expected, rtol=5 * np.finfo(np.float32).eps, atol=0
    )


def test_bilinear_includes_last_pixel_centers(rgb_patch):
    """Sampling integer positions must recover every pixel, including all edges."""
    v, u = np.indices(rgb_patch.shape[:2])
    samples, valid = bilinear(rgb_patch, u, v)
    assert valid.all()
    np.testing.assert_array_equal(samples, rgb_patch.astype(np.float32), strict=True)


def test_bilinear_on_single_column(rgb_patch):
    """A one-column image leaves only vertical interpolation."""
    column = rgb_to_gray(rgb_patch[:2, :1])
    sample, valid = bilinear(column, 0.0, 0.5)
    assert valid and sample.shape == ()
    assert sample == column.mean()


@pytest.mark.parametrize("color", [False, True])
def test_bilinear_rejects_outside_and_nonfinite_coordinates(rgb_patch, color):
    """A point just past a boundary must not round back into the image."""
    image = rgb_patch if color else rgb_patch[..., 0]
    height, width = image.shape[:2]
    u = [0, -0.1, np.nextafter(width - 1, np.inf), 0, 0, np.nan, 1]
    v = [0, 0, 0, -0.1, np.nextafter(height - 1, np.inf), 0, np.inf]

    with np.errstate(invalid="raise"):
        samples, valid = bilinear(image, u, v)
    np.testing.assert_array_equal(
        valid, [True, False, False, False, False, False, False]
    )
    np.testing.assert_array_equal(samples[0], image[0, 0])
    assert np.all(samples[1:] == 0)


def test_bilinear_requires_nonempty_spatial_axes(real_rgb):
    with pytest.raises(ValueError):
        bilinear(real_rgb[:0], 0, 0)
    with pytest.raises(ValueError):
        bilinear(real_rgb[0, :, 0], 0, 0)


def test_integral_image_prefixes(rgb_patch):
    """Check every half-open prefix, including the empty first row and column."""
    values = rgb_patch[..., 0]
    height, width = values.shape
    table = integral_image(values)
    assert table.shape == (height + 1, width + 1)
    assert table.dtype == np.int64
    for v, u in np.ndindex(table.shape):
        assert table[v, u] == values[:v, :u].sum(dtype=np.int64)


def test_integral_image_exceeds_int32(real_rgb):
    """Even a small part of a full-resolution frame can overflow int32."""
    squared = real_rgb[:1024, :1024, 0].astype(np.int32) ** 2
    expected = squared.sum(dtype=np.int64)
    assert expected > np.iinfo(np.int32).max
    assert integral_image(squared)[-1, -1] == expected


@pytest.mark.parametrize("size", [1, 3, 7])
def test_window_sums_against_direct_sums(rgb_patch, size):
    """Compare all complete windows, including the last valid top-left position."""
    values = rgb_patch[..., 0]
    windows = sliding_window_view(values, (size, size))
    expected = windows.sum(axis=(-2, -1), dtype=np.int64)
    actual = window_sums(integral_image(values), size)
    np.testing.assert_array_equal(actual, expected, strict=True)


def test_window_without_complete_rows(real_rgb):
    table = integral_image(real_rgb[:2, :5, 0])
    assert window_sums(table, 3).shape == (0, 3)


def test_invalid_sum_inputs(real_rgb):
    with pytest.raises(ValueError):
        integral_image(real_rgb)
    with pytest.raises(ValueError):
        integral_image(real_rgb[:2, :3, 0].astype(np.float32))
    with pytest.raises(ValueError):
        window_sums(integral_image(real_rgb[:2, :3, 0]), 0)
