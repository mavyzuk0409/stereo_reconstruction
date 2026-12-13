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


def test_rectified_frames_share_axes_and_a_horizontal_baseline():
    """The right center is (3, 4, 0) mm in the left frame, so b = 5 mm."""
    R21 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    t21 = np.array([[4], [-3], [0]])
    left, right, baseline = rectifying_rotations(R21, t21)
    assert baseline == 5
    np.testing.assert_allclose(
        left, [[0.6, 0.8, 0], [-0.8, 0.6, 0], [0, 0, 1]], rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(right @ R21, left, rtol=0, atol=1e-15)
    np.testing.assert_allclose(right @ t21.ravel(), [-5, 0, 0], rtol=0, atol=1e-15)
    for rotation in (left, right):
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=1e-15)
        assert np.linalg.det(rotation) == pytest.approx(1, rel=0, abs=1e-15)


@pytest.mark.parametrize(
    "rotation, translation, reason",
    [
        (np.eye(3), [0, 0, 0], "distinct"),
        (np.eye(3), [0, 0, -5], "common image plane"),
        (np.diag([1, -1, -1]), [-5, 0, 0], "common image plane"),
    ],
    ids=["coincident-centers", "forward-baseline", "opposing-axes"],
)
def test_undefined_rectified_orientation(rotation, translation, reason):
    with pytest.raises(ValueError, match=reason):
        rectifying_rotations(rotation, np.array(translation))


def test_rectification_maps_epipolar_lines_to_rows():
    """Transform Eq. (15.23) into b (v_R - v_L) / fy = 0 for ideal pixels."""
    R21 = np.array([[1, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]])
    t21 = np.array([-5.0, 0, 0])
    K = np.array([[1000, 0, 60], [0, 800, 40], [0, 0, 1]])
    E, F = epipolar_matrices(R21, t21, K, K)
    assert np.linalg.matrix_rank(E) == 2
    left, right, baseline = rectifying_rotations(R21, t21)
    # The optical axes sum to (0, 0.6, 1.8) in the left camera.
    np.testing.assert_allclose(
        left[2], np.array([0, 1, 3]) / np.sqrt(10), rtol=0, atol=1e-15
    )
    # Each homography maps rectified pixels back to ideal original pixels.
    K_inv = np.linalg.inv(K)
    H_left = K @ left.T @ K_inv
    H_right = K @ right.T @ K_inv
    expected = baseline / K[1, 1] * np.array([[0, 0, 0], [0, 0, 1], [0, -1, 0]])
    np.testing.assert_allclose(H_right.T @ F @ H_left, expected, rtol=0, atol=1e-14)


def test_calibrated_parallel_geometry():
    """Eqs. (15.36) and (15.38) give equal rows and d = fx b / Z_rect."""
    R21 = np.array([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]])
    t21 = -R21 @ np.array([95.0, 12.0, 4.0])
    left_rect, right_rect, baseline = rectifying_rotations(R21, t21)
    K = np.array([[1000.0, 0, 60], [0, 1020.0, 40], [0, 0, 1]])
    rectified_K = np.array([[800.0, 0, 70], [0, 810.0, 50], [0, 0, 1]])
    distortion = np.array([0.15, -0.03, 0.002, -0.003, 0.02])
    points = np.array([[10.0, 0, 700], [100.0, 20, 900], [30.0, -40, 800]])
    observed_left = project_points(points, K, distortion, np.eye(3), np.zeros(3))
    observed_right = project_points(points, K, distortion, R21, t21)
    left = rectify_points(observed_left, K, distortion, left_rect, rectified_K)
    right = rectify_points(observed_right, K, distortion, right_rect, rectified_K)

    X, Y, Z = (points @ left_rect.T).T
    # The 1e-12 normalized residual is scaled by focal length and rotation.
    np.testing.assert_allclose(left[:, 0], 800 * X / Z + 70, rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        right[:, 0], 800 * (X - baseline) / Z + 70, rtol=0, atol=1e-8
    )
    for view in (left, right):
        np.testing.assert_allclose(view[:, 1], 810 * Y / Z + 50, rtol=0, atol=1e-8)

    disparity = left[:, 0] - right[:, 0]
    assert np.all(disparity > 0)
    depth = disparity_to_depth(disparity, rectified_K[0, 0], baseline)
    recovered = backproject(left[:, 0], left[:, 1], depth, rectified_K)
    np.testing.assert_allclose(
        to_world(recovered, left_rect, np.zeros(3)), points, rtol=0, atol=1e-4
    )


def test_identity_rectification_includes_all_edges(real_rgb):
    """Nonzero principal point, inexact reciprocal focal length and a partial strip."""
    patch = real_rgb[321:388, 1012:1021]
    K = np.array([[10.0, 0, 3], [0, 10.0, 31], [0, 0, 1]])
    actual, valid = rectify_image(patch, K, np.zeros(5), np.eye(3), K)
    np.testing.assert_array_equal(actual, patch, strict=True)
    assert valid.shape == patch.shape[:2] and valid.dtype == np.bool_
    assert valid.all()


def test_outside_samples_are_not_clamped_to_the_edge(real_rgb):
    patch = real_rgb[321:328, 1012:1021]
    rectified_K = np.eye(3)
    rectified_K[0, 2] = 1e-6
    image, valid = rectify_image(patch, np.eye(3), np.zeros(5), np.eye(3), rectified_K)
    assert not valid[:, 0].any()
    assert valid[:, 1:].all()
    assert not image[:, 0].any()


def test_pixel_and_image_maps_are_inverse_at_a_subpixel_location(real_rgb):
    """A quarter turn maps ray (1/2, 0, 1) to (0, 1/2, 1)."""
    patch = real_rgb[321:328, 1012:1021]
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    K = np.array([[4, 0, 1], [0, 8, 2], [0, 0, 1]])
    rectified_K = np.diag([2, 2, 1])
    distortion = np.array([1.0, 0, 0.25, 0, 0])
    # The original ray distorts to (5/8, 1/16), i.e. pixel (3.5, 2.5).
    pixel = np.array([[[3.5, 2.5]]])
    actual = rectify_points(pixel, K, distortion, rotation, rectified_K)
    np.testing.assert_allclose(actual, [[0, 1]], rtol=0, atol=1e-11)

    image, valid = rectify_image(patch, K, distortion, rotation, rectified_K)
    assert valid[1, 0]
    expected = np.rint(patch[2:4, 3:5].mean(axis=(0, 1)))
    np.testing.assert_array_equal(image[1, 0], expected)


def test_rays_on_or_behind_the_camera_plane(real_rgb):
    """A quarter turn about Y makes the original ray depth 4 - u_rect."""
    patch = real_rgb[321:326, 1012:1021]
    K = np.array([[1, 0, 4], [0, 1, 2], [0, 0, 1]])
    rotation = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
    with np.errstate(divide="raise", invalid="raise"):
        image, valid = rectify_image(patch, K, np.zeros(5), rotation, K)
    assert valid[:, :4].all()
    assert not valid[:, 4:].any()
    assert not image[:, 4:].any()
    for u in (3, 4):
        with pytest.raises(ValueError, match="positive depth"):
            rectify_points(np.array([[u, 2]]), K, np.zeros(5), rotation, K)


def test_depth_uses_inverse_disparity_and_masks_invalid_samples():
    disparity = np.array([5, 10, 20, 0, -1, np.nan, np.inf, -np.inf], np.float32)
    # Rounding f_x b = 1000.1 to float32 before division loses one ULP.
    with np.errstate(all="raise"):
        depth = disparity_to_depth(disparity, 100.01, 10.0)
    expected = np.array([200.02, 100.01, 50.005] + [np.nan] * 5, np.float32)
    np.testing.assert_array_equal(depth, expected, strict=True)


@pytest.mark.parametrize("invalid", [0, -1, np.inf, np.nan])
def test_invalid_stereo_scale_is_not_a_missing_correspondence(invalid):
    disparity = np.array([1])
    for focal, baseline in ((invalid, 1), (1, invalid)):
        with pytest.raises(ValueError, match="positive"):
            disparity_to_depth(disparity, focal, baseline)


def test_backprojection_recovers_metric_points_and_both_image_locations():
    """Different focal lengths and off-axis rays expose axis and sign errors."""
    K = np.array([[100, 0, 30], [0, 120, 20], [0, 0, 1]])
    u = np.array([50, 25, 30])
    v = np.array([32, 8, 20])
    baseline = 10.0
    depth = disparity_to_depth(np.array([20, 10, 5]), K[0, 0], baseline)
    points = backproject(u, v, depth, K)
    np.testing.assert_array_equal(points, [[10, 5, 50], [-5, -10, 100], [0, 0, 200]])

    for center_x, columns in ((0, u), (baseline, [30, 15, 25])):
        projected = (points - [center_x, 0, 0]) @ K.T
        pixels = projected[:, :2] / projected[:, 2:]
        np.testing.assert_array_equal(pixels, np.column_stack((columns, v)))


def test_backprojection_preserves_missing_samples_and_rejects_broadcasting():
    u = np.array([1, 2])
    z = np.array([np.nan, 3.0])
    points = backproject(u, u, z, np.eye(3))
    assert np.isnan(points[0]).all()
    np.testing.assert_array_equal(points[1], [6, 6, 3])
    with pytest.raises(ValueError, match="coordinate"):
        backproject(u, u, z[:, None], np.eye(3))
    with pytest.raises(ValueError, match="focal"):
        backproject(u, u, z, np.diag([1, 0, 1]))


def test_world_coordinates_include_the_rectified_translation():
    left = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    rect = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    translation = rect @ np.array([2, 3, 10])
    # World origin and (1, 2, 3) project to (2, 3, 10) and (0, 4, 13)
    # in the original left camera, before the quarter turn about X.
    points = np.array([[2, -10, 3], [0, -13, 4]])
    for t in (translation, translation[:, None]):
        world = to_world(points, rect @ left, t)
        np.testing.assert_array_equal(world, [[0, 0, 0], [1, 2, 3]])


def test_integer_disparity_bounds():
    assert disparity_range(1000.0, (90.0, 210.0), 20) == (5, 11)
    with pytest.raises(ValueError):
        disparity_range(1000.0, (1.0, 2.0), 20)


def test_error_metrics_exclude_missing_values():
    assert error_metrics(np.array([1, 3, np.nan]), np.array([1, 1, 1]), 1) == {
        "mae": 1,
        "rmse": np.sqrt(2),
        "count": 2,
        "bad_fraction": 0.5,
    }
