"""Provide shared fixtures using real captured images."""

import numpy as np
import pytest

from main import _collect_calibration_points
from stereo.calibration.intrinsic import calibrate_intrinsics
from stereo.config import (
    BOARD_INNER,
    BOARD_MIN_CONTRAST,
    BOARD_REFINE_SUBPIXEL,
    CALIB_DIR,
    DIGITAL_ZOOM_TOLERANCE,
    FOCAL_LENGTH_TOLERANCE_MM,
    LEFT_IMAGE,
    MIN_CALIBRATION_VIEWS,
    RIGHT_IMAGE,
    SQUARE_SIZE_MM,
)
from stereo.image_io import (
    ImageMetadata,
    find_calibration_images,
    read_rgb,
    validate_capture_conditions,
)
from stereo.image_processing import rgb_to_gray


@pytest.fixture(scope="module")
def real_capture() -> tuple[np.ndarray, ImageMetadata]:
    """Load an original-resolution stereo image."""
    return read_rgb(LEFT_IMAGE)


@pytest.fixture(scope="module")
def real_rgb(real_capture) -> np.ndarray:
    """Provide the RGB image for image-processing tests."""
    return real_capture[0]


@pytest.fixture(scope="module")
def real_gray(real_rgb: np.ndarray) -> np.ndarray:
    """Provide a grayscale image derived from the real image."""
    return rgb_to_gray(real_rgb)


@pytest.fixture(scope="module")
def board_detection(calibration_data) -> tuple[np.ndarray, np.ndarray]:
    """Reuse the first successful detection and its original RGB image."""
    _, image_points, _, metadata = calibration_data
    image, _ = read_rgb(CALIB_DIR / metadata[0]["name"])
    return image, image_points[0].reshape(-1, 2)


@pytest.fixture(scope="session")
def calibration_data():
    """Collect corresponding points from real calibration views."""
    return _collect_calibration_points(
        find_calibration_images(CALIB_DIR),
        BOARD_INNER,
        SQUARE_SIZE_MM,
        min_contrast=BOARD_MIN_CONTRAST,
        refine_subpixel=BOARD_REFINE_SUBPIXEL,
    )


@pytest.fixture(scope="session")
def stereo_metadata() -> list[ImageMetadata]:
    """Collect capture metadata without retaining image buffers."""
    return [read_rgb(path)[1] for path in (LEFT_IMAGE, RIGHT_IMAGE)]


@pytest.fixture(scope="session")
def intrinsic_result(calibration_data, stereo_metadata):
    """Estimate shared intrinsics once per pytest session."""
    (
        object_points,
        image_points,
        image_size,
        metadata,
    ) = calibration_data

    validate_capture_conditions(
        [*metadata, *stereo_metadata],
        focal_length_tolerance_mm=FOCAL_LENGTH_TOLERANCE_MM,
        digital_zoom_tolerance=DIGITAL_ZOOM_TOLERANCE,
    )

    return calibrate_intrinsics(
        object_points,
        image_points,
        image_size,
        min_views=MIN_CALIBRATION_VIEWS,
    )
