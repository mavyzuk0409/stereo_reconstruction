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
from stereo.evaluation.reprojection import compute_reprojection_errors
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
    min_contrast: float = BOARD_MIN_CONTRAST,
    refine_subpixel: bool = BOARD_REFINE_SUBPIXEL,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    tuple[int, int],
    list[ImageMetadata],
]:
    """Collect ordered correspondences from original-resolution photographs.

    Parameters
    ----------
    calibration_files : list of Path
        Images in the order used for per-view results.
    board_inner : tuple[int, int]
        Inner corner counts (columns, rows).
    square_size_mm : float
        Distance between adjacent corners in mm.
    min_contrast : float
        Required contrast between cell classes on the 0 to 255 scale.
    refine_subpixel : bool
        Refine the detected corners with cornerSubPix.

    Returns
    -------
    object_points : list of np.ndarray
        Each accepted view shares the same read-only float32 (N, 3)
        board coordinates in mm on Z = 0.
    image_points : list of np.ndarray
        Corresponding float32 (N, 1, 2) observations in (u, v) pixels.
    image_size : tuple[int, int]
        Common (width, height) in pixels after EXIF orientation.
    accepted_views : list of ImageMetadata
        Captures in point-list order, excluding missing or ambiguous grids.

    Raises
    ------
    ValueError
        If the board settings are invalid or input image sizes differ.
    RuntimeError
        If no view is usable or the detector reports an incomplete grid.
    """
    board_mm = board_object_points(board_inner, square_size_mm)
    board_mm.flags.writeable = False
    image_points: list[np.ndarray] = []
    accepted_views: list[ImageMetadata] = []
    image_size = None

    for path in calibration_files:
        image, metadata = read_rgb(path)
        size = metadata["size_upright"]
        if image_size is None:
            image_size = size
        elif size != image_size:
            raise ValueError(
                f"Inconsistent image size: {path.name}. Expected {image_size}, got {size}."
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

        image_points.append(corners[:, None, :])
        accepted_views.append(metadata)
        width, height = size
        print(f"[OK] {path.name}: {len(corners)} corners, {width} x {height}")

    if image_size is None or not accepted_views:
        raise RuntimeError("No valid checkerboard detections obtained.")

    object_points = [board_mm] * len(accepted_views)
    return object_points, image_points, image_size, accepted_views


def calibrate_dataset(
    stereo_metadata: list[ImageMetadata],
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Fit a shared camera model and assemble the intrinsic calibration report.

    Parameters
    ----------
    stereo_metadata : list of ImageMetadata
        Left and right captures to check against the accepted calibration views.

    Returns
    -------
    K : np.ndarray
        Intrinsic matrix (3, 3) in pixels.
    distortion : np.ndarray
        Coefficients (k1, k2, p1, p2, k3).
    report : dict
        All input filenames, capture conditions and warnings. Poses and
        per-view reprojection errors follow the order of accepted_views.

    Raises
    ------
    ValueError
        If capture conditions conflict or too few views remain for calibration.
    RuntimeError
        If detection or calibration yields no usable result.
    """
    paths = find_calibration_images(CALIB_DIR)
    world_mm, pixels, size, accepted_views = collect_calibration_points(
        paths, BOARD_INNER, SQUARE_SIZE_MM
    )
    warnings = validate_capture_conditions(
        [*accepted_views, *stereo_metadata],
        focal_length_tolerance_mm=FOCAL_LENGTH_TOLERANCE_MM,
        digital_zoom_tolerance=DIGITAL_ZOOM_TOLERANCE,
    )
    K, distortion, rotations, translations_mm, opencv_rmse_px = calibrate_intrinsics(
        world_mm, pixels, size, min_views=MIN_CALIBRATION_VIEWS
    )
    global_rmse_px, per_view_rmse_px = compute_reprojection_errors(
        world_mm, pixels, K, distortion, rotations, translations_mm
    )
    report = {
        "K": K,
        "distortion": distortion,
        "distortion_order": ["k1", "k2", "p1", "p2", "k3"],
        "image_size_px": size,
        "board_inner": BOARD_INNER,
        "square_size_mm": SQUARE_SIZE_MM,
        "input_files": [p.name for p in paths],
        "accepted_views": accepted_views,
        "rotation_world_to_camera": rotations,
        "translation_mm": translations_mm,
        "opencv_rmse_px": opencv_rmse_px,
        "global_rmse_px": global_rmse_px,
        "per_view_rmse_px": per_view_rmse_px,
        "stereo_views": stereo_metadata,
        "capture_warnings": warnings,
    }
    return K, distortion, report
