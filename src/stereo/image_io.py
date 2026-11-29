"""Load image files and normalize their EXIF orientation."""

from pathlib import Path
from typing import TypedDict

import numpy as np
from PIL import Image

EXIF_CAMERA_MODEL = 272
EXIF_ORIENTATION = 274

SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})


class ImageMetadata(TypedDict):
    name: str
    orientation: int
    model: str
    size_upright: tuple[int, int]


def exif_array_orientation(image: np.ndarray, orientation: int) -> np.ndarray:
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


def read_rgb(path: str | Path) -> tuple[np.ndarray, dict]:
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
        Image metadata including the original EXIF orientation
        and the corrected image size (W, H).
    Raises
    ------
    FileNotFoundError
        If the image file does not exist.
    ValueError
        If the EXIF orientation is unsupported.
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with Image.open(path) as source:
        exif = source.getexif()

        orientation = int(exif.get(EXIF_ORIENTATION, 1))

        camera_model = str(exif.get(EXIF_CAMERA_MODEL, ""))

        image = np.array(
            source.convert("RGB"),
            dtype=np.uint8,
        )

    image = np.ascontiguousarray(image)

    height, width = image.shape[:2]

    metadata: ImageMetadata = {
        "name": path.name,
        "orientation": orientation,
        "model": camera_model,
        "size_upright": (width, height),
    }

    return image, metadata


def find_calibration_images(directory: str | Path) -> list[Path]:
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
