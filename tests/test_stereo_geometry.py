"""Relate poses, epipolar rectification, depth and metric point clouds."""

import numpy as np
import pytest

from stereo.calibration.extrinsic import epipolar_matrices, estimate_pose, relative_pose
from stereo.evaluation.metrics import error_metrics
from stereo.evaluation.reprojection import compute_reprojection_errors, project_points
from stereo.geometry.depth import disparity_to_depth
from stereo.geometry.pointcloud import backproject, to_world
from stereo.geometry.rectification import (
    rectify_image,
    rectify_points,
    rectifying_rotations,
)
from stereo.matching.disparity_range import disparity_range


@pytest.mark.integration
def test_estimate_pose_on_calibration_views(calibration_data, intrinsic_result):
    """Refit each measured view with K and lens coefficients held fixed."""
    world, observed, size, _ = calibration_data
    K, distortion, rotations, translations, _ = intrinsic_result
    _, reference = compute_reprojection_errors(
        world, observed, K, distortion, rotations, translations
    )

    errors = []
    for points, pixels in zip(world, observed, strict=True):
        R, t = estimate_pose(points, pixels, K, distortion)
        assert R.shape == (3, 3) and t.shape == (3,)
        np.testing.assert_allclose(R.T @ R, np.eye(3), rtol=0, atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0, rel=0, abs=1e-12)
        predicted = project_points(points, K, distortion, R, t)
        residuals = predicted - pixels.reshape(-1, 2)
        errors.append(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))

    # Allow one float32 pixel-coordinate step at the image's largest dimension.
    np.testing.assert_allclose(
        errors, reference, rtol=0, atol=np.spacing(np.float32(max(size)))
    )


def test_relative_pose_eliminates_the_board_frame():
    """Quarter turns about different axes expose reversed multiplication order."""
    R1 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    R2 = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    t1 = np.array([2.0, 3.0, 10.0])
    t2 = np.array([-5.0, 1.0, 12.0])
    R21, t21 = relative_pose((R1, t1[:, None]), (R2, t2))

    world = np.array([[0, 0, 0], [1, 2, 3], [-2, 1, 4], [0, 0, 1]])
    left = world @ R1.T + t1
    right = world @ R2.T + t2
    assert t21.shape == (3,)
    np.testing.assert_array_equal(left @ R21.T + t21, right)

    # In the right frame t21 is the position of the left optical center.
    center_left = -R1.T @ t1
    center_right = -R2.T @ t2
    np.testing.assert_array_equal(t21, R2 @ (center_left - center_right))


def test_epipolar_constraints_with_distinct_intrinsics():
    """Check the signed cross product and both coordinate systems in §15-1-3."""
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    translation = np.array([-6.0, 2.0, 1.0])
    left_K = np.array([[80.0, 0, 30], [0, 96, 40], [0, 0, 1]])
    right_K = np.array([[90.0, 0, 80], [0, 108, 60], [0, 0, 1]])
    E, F = epipolar_matrices(rotation, translation, left_K, right_K)

    # The same point is (2, 1, 8) on the left and (-7, 4, 9) on the right.
    left_ray = np.array([2, 1, 8]) / 8
    right_ray = np.array([-7, 4, 9]) / 9
    np.testing.assert_array_equal(
        E @ left_ray, np.cross(translation, rotation @ left_ray)
    )
    assert abs(right_ray @ E @ left_ray) < 1e-14
    assert np.linalg.matrix_rank(E) == np.linalg.matrix_rank(F) == 2

    left_pixel = np.array([50, 52, 1])
    right_pixel = np.array([10, 108, 1])
    np.testing.assert_allclose(right_K.T @ F @ left_K, E, rtol=0, atol=1e-14)
    assert abs(right_pixel @ F @ left_pixel) < 1e-14


def test_coincident_cameras_have_no_epipolar_line():
    with pytest.raises(ValueError, match="baseline"):
        epipolar_matrices(np.eye(3), np.zeros(3), np.eye(3), np.eye(3))


def test_calibrated_parallel_geometry():
    theta = 0.1
    right_rotation = np.array(
        [
            [np.cos(theta), 0, np.sin(theta)],
            [0, 1, 0],
            [-np.sin(theta), 0, np.cos(theta)],
        ]
    )
    poses = [
        (np.eye(3), np.zeros(3)),
        (right_rotation, -right_rotation @ np.array([95.0, 12.0, 4.0])),
    ]
    rotation, translation = relative_pose(*poses)
    left_rect, right_rect, baseline = rectifying_rotations(rotation, translation)
    K = np.array([[1000.0, 0, 60], [0, 1020.0, 40], [0, 0, 1]])
    distortion = np.array([0.15, -0.03, 0.002, -0.003, 0.02])
    points = np.array([[10.0, 0, 700], [100.0, 20, 900], [30.0, -40, 800]])
    essential, fundamental = epipolar_matrices(rotation, translation, K, K)
    assert np.linalg.matrix_rank(essential) == 2
    undistorted = [project_points(points, K, np.zeros(5), *pose) for pose in poses]
    left_h, right_h = [np.column_stack((p, np.ones(len(p)))) for p in undistorted]
    np.testing.assert_allclose(
        np.sum((left_h @ fundamental.T) * right_h, axis=1), 0, atol=1e-10
    )
    rectified = []
    for pose, rect in zip(poses, (left_rect, right_rect), strict=True):
        pixels = project_points(points, K, distortion, *pose)
        rectified.append(rectify_points(pixels, K, distortion, rect, K))
    left, right = rectified
    np.testing.assert_allclose(left[:, 1], right[:, 1], atol=1e-8)
    depth = disparity_to_depth(left[:, 0] - right[:, 0], K[0, 0], baseline)
    recovered = backproject(left[:, 0], left[:, 1], depth, K)
    np.testing.assert_allclose(
        to_world(recovered, left_rect, np.zeros(3)), points, atol=1e-4
    )


def test_identity_rectification_preserves_real_samples(real_rgb):
    patch = real_rgb[321:331, 1012:1030]
    actual, valid = rectify_image(patch, np.eye(3), np.zeros(5), np.eye(3), np.eye(3))
    np.testing.assert_array_equal(actual, patch)
    assert valid.all()


def test_metric_units_and_invalid_depth():
    assert disparity_range(1000.0, (90.0, 210.0), 20) == (5, 11)
    with pytest.raises(ValueError):
        disparity_range(1000.0, (1.0, 2.0), 20)
    np.testing.assert_equal(
        disparity_to_depth(np.array([0, np.nan, -1, 20]), 100.0, 10.0),
        [np.nan, np.nan, np.nan, 50.0],
    )
    assert error_metrics(np.array([1, 3, np.nan]), np.array([1, 1, 1]), 1) == {
        "mae": 1,
        "rmse": np.sqrt(2),
        "count": 2,
        "bad_fraction": 0.5,
    }
