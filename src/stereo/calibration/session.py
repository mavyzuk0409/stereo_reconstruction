"""Collect and calibrate original-resolution checkerboard views."""

from pathlib import Path

import numpy as np

from stereo.calibration.checkerboard import (
    BoardOrientationError,
    board_object_points,
    detect_board,
)
from stereo.calibration.intrinsic import calibrate_intrinsics
from stereo.config import (
    BOARD_INNER,
    BOARD_MIN_CONTRAST,
    BOARD_REFINE_SUBPIXEL,
    CALIB_DIR,
    DIGITAL_ZOOM_TOLERANCE,
    FOCAL_LENGTH_TOLERANCE_MM,
    MIN_CALIBRATION_VIEWS,
    SQUARE_SIZE_MM,
)
from stereo.evaluation.reprojection import (
    compute_reprojection_errors,
)
from stereo.image_io import (
    ImageMetadata,
    find_calibration_images,
    read_rgb,
    validate_capture_conditions,
)


def collect_calibration_points(
    calibration_files: list[Path],
    board_inner: tuple[int, int],
    square_size_mm: float,
    *,
    min_contrast: float,
    refine_subpixel: bool,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    tuple[int, int],
    list[ImageMetadata],
]:
    """Collect corresponding points and capture metadata."""
    object_points = board_object_points(
        board_inner,
        square_size_mm,
    )

    all_object_points: list[np.ndarray] = []
    all_image_points: list[np.ndarray] = []
    calibration_metadata: list[ImageMetadata] = []

    image_size: tuple[int, int] | None = None

    for path in calibration_files:
        image, metadata = read_rgb(path)

        height, width = image.shape[:2]
        current_size = (width, height)

        if image_size is None:
            image_size = current_size
        elif image_size != current_size:
            raise ValueError(
                f"Inconsistent image size: {path.name}. Expected {image_size}, got {current_size}."
            )

        try:
            corners = detect_board(
                image,
                board_inner,
                min_contrast=min_contrast,
                refine_subpixel=refine_subpixel,
            )

        except BoardOrientationError as error:
            print(f"[FAILED] {path.name}: {error}")
            continue

        if corners is None:
            print(f"[FAILED] {path.name}: Checkerboard not detected.")
            continue

        # Preserve one-to-one correspondence among object
        # points, image points, and capture metadata.
        all_object_points.append(object_points.copy())

        all_image_points.append(corners.reshape(-1, 1, 2))

        calibration_metadata.append(metadata)

        print(f"[OK] {path.name}: {len(corners)} corners, {width} x {height}")

    if not all_image_points or image_size is None:
        raise RuntimeError("No valid checkerboard detections obtained.")

    return (
        all_object_points,
        all_image_points,
        image_size,
        calibration_metadata,
    )


def calibrate_dataset(stereo_metadata: list[ImageMetadata]) -> tuple:
    """Estimate shared intrinsics, retaining per-view parameters and errors."""
    paths = find_calibration_images(CALIB_DIR)
    world, pixels, size, metadata = collect_calibration_points(
        paths,
        BOARD_INNER,
        SQUARE_SIZE_MM,
        min_contrast=BOARD_MIN_CONTRAST,
        refine_subpixel=BOARD_REFINE_SUBPIXEL,
    )
    warnings = validate_capture_conditions(
        [*metadata, *stereo_metadata],
        focal_length_tolerance_mm=FOCAL_LENGTH_TOLERANCE_MM,
        digital_zoom_tolerance=DIGITAL_ZOOM_TOLERANCE,
    )
    K, distortion, rotations, translations, opencv_rmse = calibrate_intrinsics(
        world, pixels, size, min_views=MIN_CALIBRATION_VIEWS
    )
    overall, per_view = compute_reprojection_errors(
        world, pixels, K, distortion, rotations, translations
    )
    report = {
        "K": K,
        "distortion": distortion,
        "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
        "image_size_px": size,
        "board_inner": BOARD_INNER,
        "square_size_mm": SQUARE_SIZE_MM,
        "input_files": [p.name for p in paths],
        "accepted_views": metadata,
        "rotation_world_to_camera": rotations,
        "translation_mm": translations,
        "opencv_rmse_px": opencv_rmse,
        "global_rmse_px": overall,
        "per_view_rmse_px": per_view,
        "stereo_views": stereo_metadata,
        "capture_warnings": warnings,
    }
    return K, distortion, report
