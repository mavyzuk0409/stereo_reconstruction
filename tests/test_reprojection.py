"""Check projection geometry, point weighting and measured camera residuals."""

import numpy as np
import pytest

from stereo.evaluation.reprojection import compute_reprojection_errors, project_points

# Distinct focal lengths and principal coordinates expose swaps of u and v.
K = np.array([[100.0, 0.0, 50.0], [0.0, 120.0, 60.0], [0.0, 0.0, 1.0]])
NO_DISTORTION = np.zeros(5)


def test_project_points():
    """(2, 4, 20) in the camera gives (0.1, 0.2) before pixel scaling."""
    world = np.array([[2, 4, 10]], dtype=np.float32)
    pixels = project_points(world, K, NO_DISTORTION, np.eye(3), np.array([0, 0, 10]))
    np.testing.assert_array_equal(pixels, np.array([[60.0, 84.0]]), strict=True)


def test_world_to_camera_rotation_precedes_translation():
    """A quarter-turn about Y maps (X, Y, Z) to (Z, Y, -X)."""
    R = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    t = np.array([[1], [-2], [10]])
    world = np.array([[2, 4, 3], [0, 2, 0]])

    # Camera points are (4, 2, 8) and (1, 0, 10), with different depths.
    pixels = project_points(world, K, NO_DISTORTION, R, t)
    np.testing.assert_array_equal(pixels, [[100, 90], [60, 60]])


def test_distortion_acts_on_normalized_coordinates():
    """Both points lie on one ray. At (0.3, 0.4), 1 + k1 r² = 1.125."""
    world = np.array([[3, 4, 10], [6, 8, 20]])
    coefficients = np.array([0.5, 0, 0, 0, 0])
    pixels = project_points(world, K, coefficients, np.eye(3), np.zeros(3))
    np.testing.assert_allclose(
        pixels, [[83.75, 114.0], [83.75, 114.0]], rtol=0, atol=2 * np.spacing(114.0)
    )


@pytest.mark.parametrize("offset", [-1, -2])
def test_nonpositive_camera_depth_rejects_entire_view(offset):
    world = np.array([[1, 2, 5], [1, 2, 1]])
    with pytest.raises(ValueError, match="Non-positive camera depth"):
        project_points(world, K, NO_DISTORTION, np.eye(3), np.array([0, 0, offset]))


@pytest.mark.parametrize("last_pixel, second_sse", [([50, 60], 0), ([44, 68], 100)])
def test_reprojection_rmse(last_pixel, second_sse):
    """Weight every measured point equally, including exact matches."""
    world = [np.array([[2, 4, 10]]), np.array([[1, 2, 10], [0, 0, 10]])]
    observed = [np.array([[[63, 88]]]), np.array([[60, 84], last_pixel])]
    translations = np.array([[0, 0, 10], [0, 0, 0]])

    overall, per_view = compute_reprojection_errors(
        world, observed, K, NO_DISTORTION, [np.eye(3), np.eye(3)], translations
    )

    # First view: (3, 4). Second view: one exact match and (0, 0) or (-6, 8).
    np.testing.assert_array_equal(per_view, [5, np.sqrt(second_sse / 2)])
    assert overall == np.sqrt((25 + second_sse) / 3)


@pytest.mark.parametrize(
    "observed",
    [
        np.array([[50, 60]]),  # Would broadcast across two different points.
        np.array([[[50], [60]], [[60], [84]]]),  # Wrong location of singleton axis.
        np.array([[50, 60], [np.nan, 84]]),
    ],
)
def test_invalid_correspondences_identify_the_view(observed):
    world = np.array([[0, 0, 10], [1, 2, 10]])
    with pytest.raises(ValueError, match="View 0"):
        compute_reprojection_errors(
            [world], [observed], K, NO_DISTORTION, [np.eye(3)], [np.zeros(3)]
        )


def test_missing_pose_cannot_silently_remove_a_view():
    world = [np.array([[0, 0, 10]])] * 2
    observed = [np.array([[50, 60]])] * 2
    with pytest.raises(ValueError):
        compute_reprojection_errors(
            world, observed, K, NO_DISTORTION, [np.eye(3)], [np.zeros(3)]
        )


@pytest.mark.integration
def test_reprojection_errors_match_opencv(calibration_data, intrinsic_result):
    """Compare measured calibration residuals with the independent solver RMSE."""
    world, observed, _, _ = calibration_data
    intrinsics, distortion, rotations, translations, opencv_rmse = intrinsic_result
    overall, per_view = compute_reprojection_errors(
        world, observed, intrinsics, distortion, rotations, translations
    )

    assert per_view.shape == (len(world),)
    assert np.isfinite(per_view).all() and (per_view >= 0).all()
    # Allow for float64 rotation conversion and projection at the pixel scale.
    assert overall == pytest.approx(opencv_rmse, rel=0, abs=1e-9)
