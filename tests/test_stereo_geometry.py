"""Relate poses, epipolar rectification, depth and metric point clouds."""

import numpy as np
import pytest

from stereo.calibration.extrinsic import epipolar_matrices, relative_pose
from stereo.evaluation.metrics import error_metrics
from stereo.evaluation.reprojection import project_points
from stereo.geometry.depth import disparity_to_depth
from stereo.geometry.pointcloud import backproject, to_world
from stereo.geometry.rectification import (
    rectify_image,
    rectify_points,
    rectifying_rotations,
)
from stereo.matching.disparity_range import disparity_range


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
