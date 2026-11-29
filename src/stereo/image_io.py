"""Load image files and normalize their EXIF orientation."""

from pathlib import Path
from typing import TypedDict

import numpy as np
from PIL import Image

EXIF_CAMERA_MODEL = 272
EXIF_ORIENTATION = 274
EXIF_IFD = 34665
EXIF_FOCAL_LENGTH = 37386
EXIF_DIGITAL_ZOOM_RATIO = 41988
EXIF_FOCAL_LENGTH_35MM = 41989
EXIF_LENS_MODEL = 42036


class ImageMetadata(TypedDict):
    name: str
    model: str
    lens_model: str | None
    orientation: int
    orientation_recorded: bool
    focal_length_mm: float | None
    focal_length_35mm: float | None
    digital_zoom_ratio: float | None
    size_original: tuple[int, int]
    size_upright: tuple[int, int]


def _exif_to_float(value: object) -> float | None:
    """Convert a non-negative EXIF value to float."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        return None

    if not np.isfinite(number) or number < 0:
        return None

    return number


def exif_array_orientation(
    image: np.ndarray,
    orientation: int,
) -> np.ndarray:
    """Normalize an image according to its EXIF orientation.

    Parameters
    ----------
    image : np.ndarray
        Input image with shape (H, W) or (H, W, C).
    orientation : int
        EXIF orientation value in the range 1 to 8.

    Returns
    -------
    np.ndarray
        Orientation-corrected image.

    Raises
    ------
    ValueError
        If the orientation value is unsupported.

    Notes
    -----
    Rotations and reflections preserve pixel values without
    requiring interpolation.
    """
    if orientation == 1:
        return image

    if orientation == 2:
        return np.fliplr(image)

    if orientation == 3:
        return np.rot90(image, 2)

    if orientation == 4:
        return np.flipud(image)

    if orientation == 5:
        return np.swapaxes(image, 0, 1)

    if orientation == 6:
        return np.rot90(image, -1)

    if orientation == 7:
        return np.flipud(np.fliplr(np.swapaxes(image, 0, 1)))

    if orientation == 8:
        return np.rot90(image, 1)

    raise ValueError(f"Invalid EXIF orientation: {orientation}")


def validate_capture_conditions(
    metadata_list: list[ImageMetadata],
    *,
    focal_length_tolerance_mm: float,
    digital_zoom_tolerance: float,
) -> list[str]:
    """check capture conditions for shared camera intrinsics.

    Parameters
    ----------
    metadata_list : list[ImageMetadata]
        Metadata of calibration and stereo images.
    focal_length_tolerance_mm : float
        Maximum permitted focal length difference in mm.
    digital_zoom_tolerance : float
        Maximum permitted digital zoom ratio difference.

    Returns
    -------
    list[str]
        Warnings about unavailable EXIF information

    Raises
    ------
    ValueError
        If known capture conditions are inconsistent.

    Notes
    -----
    Matching EXIF information is not sufficient to prove
    that the effective camera instrinsics are identical.
    """
    if not metadata_list:
        raise ValueError("No image metadata provided.")

    for tolerance in (
        focal_length_tolerance_mm,
        digital_zoom_tolerance,
    ):
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Invalid tolerance value.")

    warnings: list[str] = []

    # Exact agreement is required for the image coordinate
    # system and known camera or lens identifiers.
    exact_fields = (
        "size_original",
        "size_upright",
        "orientation",
        "model",
        "lens_model",
        "focal_length_35mm",
    )

    for field in exact_fields:
        known_values = {}

        for metadata in metadata_list:
            value = metadata.get(field)

            if value is None or value == "":
                warnings.append(f"{metadata['name']}: missing {field}.")
                continue

            known_values.setdefault(value, metadata["name"])

        if len(known_values) > 1:
            raise ValueError(f"Inconsistent {field}: {known_values}")

    numeric_fields = (
        ("focal_length_mm", focal_length_tolerance_mm),
        ("digital_zoom_ratio", digital_zoom_tolerance),
    )

    for field, tolerance in numeric_fields:
        values = []

        for metadata in metadata_list:
            value = metadata.get(field)

            if value is None:
                warnings.append(f"{metadata['name']}: missing {field}.")
                continue

            values.append(float(value))

        if not values:
            continue

        difference = max(values) - min(values)

        if difference > tolerance:
            raise ValueError(
                f"Inconsistent {field}: "
                f"range={min(values):.4f} to {max(values):.4f},"
                f" tolerance={tolerance:.4f}"
            )

        for metadata in metadata_list:
            if not metadata["orientation_recorded"]:
                warnings.append(
                    f"{metadata['name']}: EXIF orientation missing; assuming orientation 1."
                )

        return warnings


def read_rgb(
    path: str | Path,
) -> tuple[np.ndarray, ImageMetadata]:
    """Load an RGB image and its metadata

    Parameters
    ----------
    path : str or Path
        Path to the input image file.

    Returns
    -------
    image : np.ndarray
        Orientation-corrected RGB image with shape (H, W, 3)
        and dtype uint8.
    metadata : ImageMetadata
        Capture metadata.
        Unavailable optional EXIF values are represented by None.
    Raises
    ------
    FileNotFoundError
        If the image file does not exist.
    ValueError
        If the EXIF orientation is unsupported.

    Notes
    -----
    The original number of pixels is preserved.
    No resizing or interpolation is performed.
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with Image.open(path) as source:
        exif = source.getexif()
        exif_ifd = exif.get_ifd(EXIF_IFD)

        original_size = source.size

        orientation_recorded = EXIF_ORIENTATION in exif
        orientation = int(exif.get(EXIF_ORIENTATION, 1))

        camera_model = str(exif.get(EXIF_CAMERA_MODEL, "")).strip()

        lens_value = exif_ifd.get(
            EXIF_LENS_MODEL,
            exif.get(EXIF_LENS_MODEL),
        )

        lens_model = str(lens_value).strip() if lens_value else None

        focal_length_mm = _exif_to_float(
            exif_ifd.get(
                EXIF_FOCAL_LENGTH,
                exif.get(EXIF_FOCAL_LENGTH),
            )
        )

        focal_length_35mm = _exif_to_float(
            exif_ifd.get(
                EXIF_FOCAL_LENGTH_35MM,
                exif.get(EXIF_FOCAL_LENGTH_35MM),
            )
        )

        digital_zoom_ratio = _exif_to_float(
            exif_ifd.get(
                EXIF_DIGITAL_ZOOM_RATIO,
                exif.get(EXIF_DIGITAL_ZOOM_RATIO),
            )
        )

        # Zero focal length does not provide usable geometry.
        focal_length_mm = focal_length_mm or None
        focal_length_35mm = focal_length_35mm or None

        # EXIF uses zero to indicate that digital zoom was
        # not applied. Normalize if to the equivalent ratio.
        if digital_zoom_ratio == 0.0:
            digital_zoom_ratio = 1.0

        # Own the pixel buffer independently of the file.
        image = np.array(
            source.convert("RGB"),
            dtype=np.uint8,
        )

    image = exif_array_orientation(
        image,
        orientation,
    )

    # Remove negative strides introduced by reflections
    # and ensure compatibility with OpenCV
    image = np.ascontiguousarray(image)

    height, width = image.shape[:2]

    metadata: ImageMetadata = {
        "name": path.name,
        "model": camera_model,
        "lens_model": lens_model,
        "orientation": orientation,
        "orientation_recorded": orientation_recorded,
        "focal_length_mm": focal_length_mm,
        "focal_length_35mm": focal_length_35mm,
        "digital_zoom_ratio": digital_zoom_ratio,
        "size_original": original_size,
        "size_upright": (width, height),
    }

    return image, metadata


def find_calibration_images(
    directory: str | Path,
) -> list[Path]:
    """Collect supported image files from a calibration directory.

    Parameters
    ----------
    directory : str or Path
        Directory containing calibration images.

    Returns
    -------
    list[Path]
        Image paths sorted by filename.

    Raises
    ------
    NotADirectoryError
        If the specified directory does not exist.
    FileNotFoundError
        If no supported image files are found.
    """
    directory = Path(directory)

    if not directory.is_dir():
        raise NotADirectoryError(directory)

    image_paths = sorted(
        path
        for path in directory.iterdir()
        if (path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS)
    )

    if not image_paths:
        raise FileNotFoundError(f"No calibration images: found in {directory}")

    return image_paths
