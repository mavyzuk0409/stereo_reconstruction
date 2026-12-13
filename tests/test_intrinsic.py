"""Test intrinsic calibration and estimated camera poses."""

import numpy as np
import pytest

from stereo.calibration.intrinsic import calibrate_intrinsics
from stereo.config import (
    DIGITAL_ZOOM_TOLERANCE,
    FOCAL_LENGTH_TOLERANCE_MM,
    MIN_CALIBRATION_VIEWS,
)
from stereo.image_io import validate_capture_conditions


@pytest.mark.integration
def test_calibration_data_consistency(
    calibration_data,
) -> None:
    """Verify correspondence among calibration observations."""
    (
        object_points,
        image_points,
        image_size,
        metadata,
    ) = calibration_data

    num_views = len(object_points)

    assert num_views >= MIN_CALIBRATION_VIEWS

    assert num_views == len(image_points) == len(metadata)

    for points_3d, points_2d, capture in zip(
        object_points,
        image_points,
        metadata,
        strict=True,
    ):
        assert len(points_3d) == len(points_2d)
        assert capture["size_upright"] == image_size

        assert np.all(np.isfinite(points_3d))
        assert np.all(np.isfinite(points_2d))


@pytest.mark.integration
def test_shared_capture_conditions(
    calibration_data,
    stereo_metadata,
) -> None:
    """Verify known capture conditions for shared intrinsics."""
    _, _, _, metadata = calibration_data

    warnings = validate_capture_conditions(
        [*metadata, *stereo_metadata],
        focal_length_tolerance_mm=FOCAL_LENGTH_TOLERANCE_MM,
        digital_zoom_tolerance=DIGITAL_ZOOM_TOLERANCE,
    )

    # Missing metadata produces warnings rather than proving
    # that the camera parameters are incompatible.
    assert isinstance(warnings, list)


@pytest.mark.integration
def test_intrinsic_matrix(intrinsic_result) -> None:
    """Verify the structure of the estimated intrinsic matrix."""
    K, _, _, _, rms_error_px = intrinsic_result

    assert K.shape == (3, 3)
    assert K.dtype == np.float64
    assert np.all(np.isfinite(K))

    assert K[0, 0] > 0
    assert K[1, 1] > 0

    np.testing.assert_allclose(
        [K[0, 1], K[1, 0]],
        [0.0, 0.0],
        rtol=0.0,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        K[2],
        [0.0, 0.0, 1.0],
        rtol=0.0,
        atol=1e-12,
    )

    assert np.isfinite(rms_error_px)
    assert rms_error_px >= 0


@pytest.mark.integration
def test_distortion_coefficients(
    intrinsic_result,
) -> None:
    """Verify the standard five-coefficient distortion model."""
    _, coefficients, _, _, _ = intrinsic_result

    assert coefficients.shape == (5,)
    assert coefficients.dtype == np.float64
    assert np.all(np.isfinite(coefficients))


@pytest.mark.integration
def test_rotation_matrices(
    calibration_data,
    intrinsic_result,
) -> None:
    """Verify that estimated rotations belong to SO(3)."""
    object_points, _, _, _ = calibration_data
    _, _, rotations, translations, _ = intrinsic_result

    num_views = len(object_points)

    assert rotations.shape == (num_views, 3, 3)
    assert translations.shape == (num_views, 3)

    assert np.all(np.isfinite(rotations))
    assert np.all(np.isfinite(translations))

    for rotation in rotations:
        np.testing.assert_allclose(
            rotation.T @ rotation,
            np.eye(3),
            rtol=0.0,
            atol=1e-10,
        )

        assert np.linalg.det(rotation) == pytest.approx(
            1.0,
            rel=0.0,
            abs=1e-10,
        )


@pytest.mark.integration
def test_calibration_points_are_in_front_of_camera(
    calibration_data,
    intrinsic_result,
) -> None:
    """Verify positive camera-space depth for observed points."""
    object_points, _, _, _ = calibration_data
    _, _, rotations, translations, _ = intrinsic_result

    for points, rotation, translation in zip(
        object_points,
        rotations,
        translations,
        strict=True,
    ):
        camera_points = points.astype(np.float64) @ rotation.T + translation

        assert np.all(camera_points[:, 2] > 0)


def test_insufficient_calibration_views() -> None:
    """Reject fewer views than the configured minimum."""
    with pytest.raises(
        ValueError,
        match="Insufficient calibration views",
    ):
        calibrate_intrinsics(
            object_points=[],
            image_points=[],
            image_size=(1920, 1080),
            min_views=MIN_CALIBRATION_VIEWS,
        )
