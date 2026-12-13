"""Check calibration geometry and scale using measured checkerboard corners."""

import numpy as np
import pytest

from stereo.calibration.intrinsic import calibrate_intrinsics
from stereo.config import MIN_CALIBRATION_VIEWS


@pytest.mark.integration
def test_common_camera_model(calibration_data, stereo_metadata, intrinsic_result):
    """The calibration and stereo photographs must share one pixel grid."""
    world, pixels, size, captures = calibration_data
    assert len(world) == len(pixels) == len(captures) >= MIN_CALIBRATION_VIEWS
    assert all(
        capture["size_upright"] == size for capture in [*captures, *stereo_metadata]
    )

    K, distortion, _, _, rmse_px = intrinsic_result
    assert K.shape == (3, 3) and K.dtype == np.float64
    assert np.isfinite(K).all() and K[0, 0] > 0 and K[1, 1] > 0
    assert K[0, 1] == K[1, 0] == 0
    np.testing.assert_array_equal(K[2], [0, 0, 1])
    assert distortion.shape == (5,) and distortion.dtype == np.float64
    assert np.isfinite(distortion).all()
    assert np.isfinite(rmse_px) and rmse_px >= 0


@pytest.mark.integration
def test_world_to_camera_poses(calibration_data, intrinsic_result):
    """Verify proper rotations and positive depths in every camera frame."""
    world, _, _, _ = calibration_data
    _, _, rotations, translations, _ = intrinsic_result
    assert rotations.shape == (len(world), 3, 3)
    assert translations.shape == (len(world), 3)
    assert np.isfinite(translations).all()

    for points, R, t in zip(world, rotations, translations, strict=True):
        np.testing.assert_allclose(R.T @ R, np.eye(3), rtol=0, atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0, rel=0, abs=1e-12)
        depth_mm = points @ R[2] + t[2]
        assert np.all(depth_mm > 0)


@pytest.mark.integration
def test_board_scale_changes_only_translation(calibration_data, intrinsic_result):
    """Scaling P_w and t equally leaves X/Z and Y/Z unchanged in every view."""
    world, pixels, size, _ = calibration_data
    K, distortion, rotations, translations, rmse_px = intrinsic_result

    # Reuse the same measurements in the alternative (N, 2) input format.
    scaled = calibrate_intrinsics(
        [2 * points for points in world],
        [points.reshape(-1, 2).astype(np.float64) for points in pixels],
        size,
        min_views=MIN_CALIBRATION_VIEWS,
    )

    # Changing the world scale can change the optimizer's stopping iteration.
    # Compare at the precision of the float32 input points, including near zero.
    expected = (K, distortion, rotations, 2 * translations, rmse_px)
    eps = np.finfo(np.float32).eps
    names = ("K", "distortion", "rotation", "translation", "RMSE")
    for name, actual, reference in zip(names, scaled, expected, strict=True):
        np.testing.assert_allclose(actual, reference, rtol=eps, atol=eps, err_msg=name)


@pytest.fixture
def views(calibration_data):
    """Isolate changes to the second view from the shared calibration data."""
    world, pixels, size, _ = calibration_data
    world, pixels = list(world), list(pixels)
    world[1] = world[1].copy()
    pixels[1] = pixels[1].copy()
    return world, pixels, size


@pytest.mark.integration
def test_missing_observation(views):
    world, pixels, size = views
    pixels[1] = pixels[1][:-1]
    with pytest.raises(ValueError, match="View 1: .*matching"):
        calibrate_intrinsics(world, pixels, size, min_views=MIN_CALIBRATION_VIEWS)


@pytest.mark.integration
def test_nonfinite_observation(views):
    world, pixels, size = views
    pixels[1][0] = np.nan
    with pytest.raises(ValueError, match="View 1: .*non-finite"):
        calibrate_intrinsics(world, pixels, size, min_views=MIN_CALIBRATION_VIEWS)


@pytest.mark.integration
def test_off_plane_corner(views):
    world, pixels, size = views
    world[1][0, 2] = 1
    with pytest.raises(ValueError, match="View 1: .*Z = 0"):
        calibrate_intrinsics(world, pixels, size, min_views=MIN_CALIBRATION_VIEWS)


@pytest.mark.integration
@pytest.mark.parametrize("count, reason", [(3, "four"), (4, "collinear")])
def test_insufficient_planar_constraints(views, count, reason):
    """Four corners in one row still cannot establish a homography."""
    world, pixels, size = views
    row = np.flatnonzero(world[1][:, 1] == 0)
    column = np.flatnonzero(world[1][:, 0] == 0)
    line = max(row, column, key=len)[:count]
    world[1] = world[1][line]
    pixels[1] = pixels[1][line]
    with pytest.raises(ValueError, match=f"View 1: .*{reason}"):
        calibrate_intrinsics(world, pixels, size, min_views=MIN_CALIBRATION_VIEWS)


def test_insufficient_calibration_views():
    with pytest.raises(ValueError, match="Insufficient calibration views"):
        calibrate_intrinsics([], [], (1920, 1080), min_views=MIN_CALIBRATION_VIEWS)
