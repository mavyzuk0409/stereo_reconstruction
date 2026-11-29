"""Run the stereo reconstruction program."""

from pathlib import Path

import numpy as np

from stereo.calibration.checkerboard import (
    BoardOrientationError,
    board_object_points,
    detect_board,
)
from stereo.config import (
    BOARD_INNER,
    BOARD_MIN_CONTRAST,
    BOARD_REFINE_SUBPIXEL,
    CALIB_DIR,
    LEFT_IMAGE,
    RIGHT_IMAGE,
    SQUARE_SIZE_MM,
)
from stereo.image_io import (
    find_calibration_images,
    read_rgb,
)
from stereo.image_processing import rgb_to_gray


def _collect_calibration_points(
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
]:
    """Collect corresponding object and imagepoints.

    Parameters
    ----------
    calibration_files : list[Path]
        Paths to calibration images.
    board_inner : tuple[int, int]
        Number of inner corners as (columns, rows).
    square_size_mm : float
        Checkerboard square size in mm.
    min_contrast : float
        Minimum contrast for orientation estimation.
    refine_subpixel : bool
        Whether to apply additional subpixel refinement.

    Returns
    -------
    all_object_points : list[np.ndarray]
        Object point arrays with shape (N, 3).
    all_image_points : list[np.ndarray]
        Image point arrays with shape (N, 1, 2).
    image_size : tuple[int, int]
        Common. image size as (width, height).

    Raises
    ------
    ValueError
        If calibration image have inconsistent dimensions.
    RuntimeError
        If no valid checkerboard detectons are obtained.
    """
    object_points = board_object_points(
        board_inner,
        square_size_mm,
    )

    all_object_points: list[np.ndarray] = []
    all_image_points: list[np.ndarray] = []

    image_size: tuple[int, int] | None = None

    for path in calibration_files:
        image, _ = read_rgb(path)

        height, width = image.shape[:2]
        current_size = (width, height)

        # A common intrisic matrix assumes a consistent
        # image coordinate system across calibration views.
        if image_size is None:
            image_size = current_size
        elif image_size != current_size:
            raise ValueError(
                f"Inconsistent image size: {path.name}.Expected {image_size}, got {current_size}."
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
            print(f"[FAILED] {path.name}:Checkerboard not detected.")
            continue

        # Each successful image must have a corresponding
        # set of object points in the same corner order.
        all_object_points.append(object_points.copy())

        # Match the point layout accepted by OpenCV
        all_image_points.append(corners.reshape(-1, 1, 2))

        print(f"[OK] {path.name}: {len(corners)} corners, {width} x {height}")

    if not all_image_points or image_size is None:
        raise RuntimeError("No valid checkerboard obtained.")

    return (
        all_object_points,
        all_image_points,
        image_size,
    )


def main() -> None:
    """Load stereo images and collect calibration points."""
    calibration_files = find_calibration_images(CALIB_DIR)

    left_rgb, left_meta = read_rgb(LEFT_IMAGE)
    right_rgb, right_meta = read_rgb(RIGHT_IMAGE)

    left_gray = rgb_to_gray(left_rgb)
    right_gray = rgb_to_gray(right_rgb)

    print("Calibration images:", len(calibration_files))

    print("Left RGB:", left_rgb.shape)
    print("Right RGB:", right_rgb.shape)

    print("Left Grayscale:", left_gray.shape)
    print("Right Grayscale:", right_gray.shape)

    print("Left metadata:", left_meta)
    print("Right metadata:", right_meta)

    (
        all_object_points,
        all_image_points,
        image_size,
    ) = _collect_calibration_points(
        calibration_files,
        BOARD_INNER,
        SQUARE_SIZE_MM,
        min_contrast=BOARD_MIN_CONTRAST,
        refine_subpixel=BOARD_REFINE_SUBPIXEL,
    )

    print("\nCalibration data")
    print("------------------")

    print("Image size", image_size)
    print("Successful images:", len(all_image_points))
    print("Object points:", all_object_points[0].shape)
    print("Image points:", all_image_points[0].shape)


if __name__ == "__main__":
    main()
