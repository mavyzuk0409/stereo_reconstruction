from pathlib import Path

import numpy as np
from PIL import Image


def exif_array_orientation(image: np.ndarray, orientation: int) -> np.ndarray:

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


def read_rpg(path: str | Path) -> tuple[np.ndarray, dict]:

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with Image.open(path) as im:
        exif = im.getexif()
        orientation = int(exif.get(274, 1))

        image = np.asarray(im.convert("RGB"))

        metadata = {
            "name": path.name,
            "orientation": orientation,
            "model": str(exif.get(272, "")),
        }

    image = exif_array_orientation(image, orientation)

    image = np.ascontiguousarray(image)

    height, width = image.shape[:2]

    metadata["size_upright"] = (width, height)

    return image, metadata


def find_calibration_images(directory: str | Path) -> list[Path]:

    directory = Path(directory)

    if not directory.is_dir():
        raise NotADirectoryError(directory)

    files = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not files:
        raise FileNotFoundError("Calibration images not found.")

    return files
