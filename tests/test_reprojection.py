"""Test camera projection and reprojection error calculations."""

import numpy as np
import pytest

from stereo.evaluation.reprojection import (
    compute_reprojection_errors,
    project_points,
)


def test_project_points() -> None:
    """Verify perspective projection against an analytical result."""
    object_points = np.array([[2.0, 4.0, 10.0]])

    camera_matrix = np.array(
        [
            [100.0, 0.0, 50.0],
            [0.0, 120.0, 60.0],
            [0.0, 0.0, 1.0],
        ]
    )

    distortion_coefficients = np.zeros(5)

    rotation = np.eye(3)
    translation = np.array([0.0, 0.0, 10.0])

    expected = np.array([[60.0, 84.0]])

    actual = project_points(
        object_points,
        camera_matrix,
        distortion_coefficients,
        rotation,
        translation,
    )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=0.0,
        atol=1e-12,
    )


def test_project_points_rejects_nonpositive_depth() -> None:
    """Reject points outside the valid camera depth domain."""
    object_points = np.array([[0.0, 0.0, 0.0]])

    camera_matrix = np.eye(3)
    distortion_coefficients = np.zeros(5)

    rotation = np.eye(3)
    translation = np.zeros(3)

    with pytest.raises(ValueError, match="Non-positive"):
        project_points(
            object_points,
            camera_matrix,
            distortion_coefficients,
            rotation,
            translation,
        )


def test_reprojection_rmse() -> None:
    """Verify global RMSE for views with unequal point counts."""
    camera_matrix = np.array(
        [
            [100.0, 0.0, 50.0],
            [0.0, 120.0, 60.0],
            [0.0, 0.0, 1.0],
        ]
    )

    distortion_coefficients = np.zeros(5)

    rotation_matrices = np.repeat(
        np.eye(3)[None, ...],
        2,
        axis=0,
    )

    translation_vectors = np.array(
        [
            [0.0, 0.0, 10.0],
            [0.0, 0.0, 10.0],
        ]
    )

    object_points = [
        np.array([[2.0, 4.0, 10.0]]),
        np.array(
            [
                [2.0, 4.0, 10.0],
                [0.0, 0.0, 10.0],
            ]
        ),
    ]

    image_points = [
        np.array([[63.0, 88.0]]),
        np.array(
            [
                [60.0, 84.0],
                [50.0, 60.0],
            ]
        ),
    ]

    expected_per_view = np.array([5.0, 0.0])

    # The global RMSE must weight all observed points
    # equally rather than averaging individual view RMSEs.
    expected_global = np.sqrt(25.0 / 3.0)

    global_rmse, per_view_rmse = compute_reprojection_errors(
        object_points,
        image_points,
        camera_matrix,
        distortion_coefficients,
        rotation_matrices,
        translation_vectors,
    )

    assert global_rmse == pytest.approx(
        expected_global,
        rel=0.0,
        abs=1e-12,
    )

    np.testing.assert_allclose(
        per_view_rmse,
        expected_per_view,
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.integration
def test_reprojection_errors_match_opencv(
    calibration_data,
    intrinsic_result,
) -> None:
    """Compare scratch reprojection RMSE with OpenCV."""
    object_points, image_points, _, _ = calibration_data

    (
        camera_matrix,
        distortion_coefficients,
        rotation_matrices,
        translation_vectors,
        opencv_rmse_px,
    ) = intrinsic_result

    global_rmse_px, per_view_rmse_px = compute_reprojection_errors(
        object_points,
        image_points,
        camera_matrix,
        distortion_coefficients,
        rotation_matrices,
        translation_vectors,
    )

    assert per_view_rmse_px.shape == (len(image_points),)

    assert np.all(np.isfinite(per_view_rmse_px))
    assert np.all(per_view_rmse_px >= 0)

    # Allow small differences caused by the numerical
    # precision of the projection implementations.
    assert global_rmse_px == pytest.approx(
        opencv_rmse_px,
        rel=1e-4,
        abs=1e-3,
    )

    point_counts = np.array([len(points) for points in image_points])

    expected_global = np.sqrt(
        np.average(
            per_view_rmse_px**2,
            weights=point_counts,
        )
    )

    assert global_rmse_px == pytest.approx(
        expected_global,
        rel=1e-10,
        abs=1e-10,
    )
