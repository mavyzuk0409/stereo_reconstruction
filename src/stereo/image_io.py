"""Read original-resolution RGB images and check capture conditions."""

from collections import ChainMap
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from PIL import ExifTags, Image

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

EXIF_CAMERA_MODEL = ExifTags.Base.Model
EXIF_ORIENTATION = ExifTags.Base.Orientation
EXIF_IFD = ExifTags.IFD.Exif
EXIF_FOCAL_LENGTH = ExifTags.Base.FocalLength
EXIF_DIGITAL_ZOOM_RATIO = ExifTags.Base.DigitalZoomRatio
EXIF_FOCAL_LENGTH_35MM = ExifTags.Base.FocalLengthIn35mmFilm
EXIF_LENS_MODEL = ExifTags.Base.LensModel


class ImageMetadata(TypedDict):
    """Capture conditions and (width, height) before and after orientation."""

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


def exif_array_orientation(image: np.ndarray, orientation: int) -> np.ndarray:
    """Apply the EXIF rotation or reflection without resampling.

    Parameters
    ----------
    image : np.ndarray
        Pixel array with shape (H, W) or (H, W, C).
    orientation : int
        EXIF orientation code from 1 to 8.

    Returns
    -------
    np.ndarray
        View with unchanged dtype and channels. Codes 5 to 8 swap H and W.

    Raises
    ------
    ValueError
        If the orientation code is unsupported.
    """
    match orientation:
        case 1:
            return image
        case 2:
            return np.fliplr(image)
        case 3:
            return np.rot90(image, 2)
        case 4:
            return np.flipud(image)
        case 5:
            return image.swapaxes(0, 1)
        case 6:
            return np.rot90(image, -1)
        case 7:
            return np.flip(image.swapaxes(0, 1), axis=(0, 1))
        case 8:
            return np.rot90(image, 1)
        case _:
            raise ValueError(f"Invalid EXIF orientation: {orientation}")


def _exif_number(
    tags: Mapping[int, Any], tag: ExifTags.Base, filename: str
) -> float | None:
    """Read a nonnegative EXIF number, distinguishing missing and invalid tags."""
    if tag not in tags:
        return None

    value = tags[tag]
    message = f"{filename}: invalid EXIF {tag.name}={value!r}"
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError, ZeroDivisionError) as error:
        raise ValueError(message) from error
    if not np.isfinite(result) or result < 0:
        raise ValueError(message)
    return result


def read_rgb(path: str | Path) -> tuple[np.ndarray, ImageMetadata]:
    """Read the original pixels in upright RGB order and their capture metadata.

    Parameters
    ----------
    path : str or Path
        Input image file.

    Returns
    -------
    image : np.ndarray
        C-contiguous uint8 RGB array of shape (H, W, 3), with values in [0, 255].
    metadata : ImageMetadata
        Sizes in (width, height) order. Missing numeric tags and lens model
        are None. A missing camera model is an empty string. An absent
        orientation is recorded separately from an explicit code of 1.

    Raises
    ------
    FileNotFoundError
        If the path is not a file.
    ValueError
        If the orientation is unsupported or a numeric capture tag is invalid.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    with Image.open(path) as source:
        original_size = source.size
        exif = source.getexif()
        orientation = int(exif.get(EXIF_ORIENTATION, 1))
        orientation_recorded = EXIF_ORIENTATION in exif
        model = str(exif.get(EXIF_CAMERA_MODEL, "")).strip()

        # Some cameras store capture tags in the main directory instead.
        tags = ChainMap(exif.get_ifd(EXIF_IFD), exif)

        # Zero means unknown for focal lengths and no magnification for zoom.
        focal_length_mm = _exif_number(tags, EXIF_FOCAL_LENGTH, path.name) or None
        focal_length_35mm = (
            _exif_number(tags, EXIF_FOCAL_LENGTH_35MM, path.name) or None
        )
        zoom = _exif_number(tags, EXIF_DIGITAL_ZOOM_RATIO, path.name)
        lens = tags.get(EXIF_LENS_MODEL)
        rgb = np.array(source.convert("RGB"), dtype=np.uint8)

    # Reflections can introduce negative strides, which OpenCV cannot use directly.
    image = np.ascontiguousarray(exif_array_orientation(rgb, orientation))
    height, width = image.shape[:2]
    metadata: ImageMetadata = {
        "name": path.name,
        "model": model,
        "lens_model": str(lens).strip() if lens else None,
        "orientation": orientation,
        "orientation_recorded": orientation_recorded,
        "focal_length_mm": focal_length_mm,
        "focal_length_35mm": focal_length_35mm,
        "digital_zoom_ratio": 1.0 if zoom == 0 else zoom,
        "size_original": original_size,
        "size_upright": (width, height),
    }
    return image, metadata


def validate_capture_conditions(
    metadata_list: list[ImageMetadata],
    *,
    focal_length_tolerance_mm: float,
    digital_zoom_tolerance: float,
) -> list[str]:
    """Check whether known capture conditions permit shared intrinsics.

    Parameters
    ----------
    metadata_list : list[ImageMetadata]
        Calibration and stereo image metadata returned by read_rgb.
    focal_length_tolerance_mm : float
        Maximum allowed spread of physical focal lengths in mm.
    digital_zoom_tolerance : float
        Maximum allowed spread of dimensionless zoom ratios.

    Returns
    -------
    list[str]
        Warnings identifying each image and its missing fields. Agreement
        among known tags alone does not establish identical intrinsics.

    Raises
    ------
    ValueError
        If the list is empty, a tolerance is negative or nonfinite,
        or the known capture conditions disagree.
    """
    if not metadata_list:
        raise ValueError("No image metadata provided.")

    exact_fields = (
        "size_original",
        "size_upright",
        "orientation",
        "model",
        "lens_model",
        "focal_length_35mm",
    )
    tolerances = {
        "focal_length_mm": focal_length_tolerance_mm,
        "digital_zoom_ratio": digital_zoom_tolerance,
    }
    for field, tolerance in tolerances.items():
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError(f"Invalid tolerance for {field}: {tolerance}")

    warnings: list[str] = []
    for field in (*exact_fields, *tolerances):
        # Keep the first filename for each distinct value to locate mismatches.
        known = {}
        for capture in metadata_list:
            value = capture.get(field)
            if value is None or value == "":
                warnings.append(f"{capture['name']}: missing {field}.")
            else:
                known.setdefault(value, capture["name"])

        if len(known) < 2:
            continue
        if field in exact_fields:
            raise ValueError(f"Inconsistent {field}: {known}")

        low, high = min(known), max(known)
        if high - low > tolerances[field]:
            raise ValueError(
                f"Inconsistent {field}: range={low:.4f} to {high:.4f}, "
                f"tolerance={tolerances[field]:.4f}"
            )

    for capture in metadata_list:
        if not capture["orientation_recorded"]:
            warnings.append(
                f"{capture['name']}: EXIF orientation missing; assuming orientation 1."
            )
    return warnings


def find_calibration_images(directory: str | Path) -> list[Path]:
    """Collect JPEG and PNG calibration images in filename order.

    Parameters
    ----------
    directory : str or Path
        Calibration image directory.

    Returns
    -------
    list[Path]
        Sorted paths to supported files directly in the directory.

    Raises
    ------
    NotADirectoryError
        If the given path is not a directory.
    FileNotFoundError
        If the directory contains no supported images.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(directory)

    paths = sorted(
        path
        for path in directory.iterdir()
        if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS and path.is_file()
    )
    if not paths:
        raise FileNotFoundError(f"No calibration images found in {directory}")
    return paths
