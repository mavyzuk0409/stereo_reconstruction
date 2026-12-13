"""Test metric grid geometry and orientation on original camera images."""

import cv2
import numpy as np
import pytest

from stereo.calibration.checkerboard import (
    BoardOrientationError,
    board_object_points,
    detect_board,
    orient_board_corners,
)
from stereo.config import BOARD_INNER, BOARD_MIN_CONTRAST, SQUARE_SIZE_MM


@pytest.mark.parametrize(
    "dimensions, spacing", [(BOARD_INNER, SQUARE_SIZE_MM), ((4, 3), 12.5)]
)
def test_world_grid_axes_and_scale(dimensions, spacing):
    """Directed steps distinguish swapped axes and reflections from correct spacing."""
    columns, rows = dimensions
    points = board_object_points(dimensions, spacing)
    assert points.shape == (rows * columns, 3)
    assert points.dtype == np.float32 and points.flags.c_contiguous

    grid = points.reshape(rows, columns, 3)
    np.testing.assert_array_equal(grid[0, 0], [0, 0, 0])
    assert np.all(np.diff(grid, axis=1) == [spacing, 0, 0])
    assert np.all(np.diff(grid, axis=0) == [0, spacing, 0])


@pytest.mark.parametrize("spacing", [0, -1, np.nan, np.inf])
def test_invalid_grid_scale(spacing):
    with pytest.raises(ValueError, match="spacing"):
        board_object_points(BOARD_INNER, spacing)


@pytest.mark.parametrize("dimensions", [(3, 3), (4, 6)])
def test_equal_parity_allows_geometry_but_not_orientation(real_rgb, dimensions):
    """A half-turn preserves the cell colors on these boards."""
    board_object_points(dimensions, SQUARE_SIZE_MM)
    with pytest.raises(ValueError, match="ambiguous"):
        detect_board(real_rgb, dimensions, min_contrast=BOARD_MIN_CONTRAST)


@pytest.mark.parametrize("threshold", [0, 255, np.nan])
def test_invalid_contrast_threshold(real_rgb, threshold):
    with pytest.raises(ValueError, match="threshold"):
        detect_board(real_rgb, BOARD_INNER, min_contrast=threshold)


@pytest.fixture(scope="module")
def detected(real_rgb):
    """Exercise the detector directly on the left photograph."""
    points = detect_board(real_rgb, BOARD_INNER, min_contrast=BOARD_MIN_CONTRAST)
    assert points is not None
    return points


@pytest.mark.integration
def test_detected_origin_is_dark(real_rgb, detected):
    """Check the polarity independently at the nearest diagonal midpoints."""
    columns, rows = BOARD_INNER
    assert detected.shape == (columns * rows, 2)
    assert detected.dtype == np.float32 and detected.flags.c_contiguous
    height, width = real_rgb.shape[:2]
    assert np.all((0 <= detected) & (detected <= [width - 1, height - 1]))

    # Sample the green channel directly, without the production luma or interpolation.
    grid = detected.reshape(rows, columns, 2)
    midpoints = (grid[:-1, :-1] + grid[1:, 1:]) / 2
    u, v = np.moveaxis(np.rint(midpoints).astype(int), -1, 0)
    green = real_rgb[v, u, 1]
    dark = np.concatenate((green[::2, ::2], green[1::2, 1::2]), axis=None)
    light = np.concatenate((green[::2, 1::2], green[1::2, ::2]), axis=None)
    assert dark.max() < light.min()


@pytest.mark.integration
def test_orientation_preserves_point_ids(real_gray, detected):
    """Both possible traversals must yield the same complete ordered array."""
    for order in (detected, detected[::-1]):
        ordered = orient_board_corners(real_gray, order, BOARD_INNER)
        np.testing.assert_array_equal(ordered, detected, strict=True)
        assert ordered.flags.c_contiguous


@pytest.mark.integration
def test_additional_refinement_preserves_correspondence(real_rgb, detected):
    raw = detect_board(
        real_rgb, BOARD_INNER, min_contrast=BOARD_MIN_CONTRAST, refine_subpixel=False
    )
    assert raw is not None
    assert not np.array_equal(raw, detected)  # Refinement moves points on this image.
    # After refinement each point must still be closest to its own SB detection.
    distances = np.linalg.norm(detected[:, None] - raw[None, :], axis=-1)
    np.testing.assert_array_equal(distances.argmin(axis=1), np.arange(len(raw)))


@pytest.mark.integration
def test_unreliable_contrast_does_not_assign_point_ids(real_gray, detected):
    with pytest.raises(BoardOrientationError, match="contrast"):
        orient_board_corners(real_gray, detected, BOARD_INNER, min_contrast=254)


@pytest.mark.integration
@pytest.mark.parametrize("u", [-0.5, np.nan])
def test_invalid_corner_cannot_hide_behind_a_valid_cell_mean(real_gray, detected, u):
    points = detected.copy()
    points[0, 0] = u
    with pytest.raises(BoardOrientationError, match="coordinates"):
        orient_board_corners(real_gray, points, BOARD_INNER)


@pytest.mark.integration
def test_incomplete_detection_is_an_error(monkeypatch, real_rgb, detected):
    """A detector claiming success with a partial grid must not skip a view silently."""

    def partial_grid(image, pattern_size, flags):
        return True, detected[:-1]

    monkeypatch.setattr(cv2, "findChessboardCornersSB", partial_grid)
    with pytest.raises(RuntimeError, match="corners"):
        detect_board(real_rgb, BOARD_INNER, min_contrast=BOARD_MIN_CONTRAST)


@pytest.mark.integration
def test_no_grid_in_background_crop(real_rgb):
    """The upper-left region of the left photograph contains no complete board."""
    crop = real_rgb[:120, :160]
    assert detect_board(crop, BOARD_INNER, min_contrast=BOARD_MIN_CONTRAST) is None
