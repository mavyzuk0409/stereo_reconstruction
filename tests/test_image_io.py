"""Check image loading, EXIF interpretation and shared capture conditions."""

from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image, ImageOps

from stereo.config import (
    DIGITAL_ZOOM_TOLERANCE,
    FOCAL_LENGTH_TOLERANCE_MM,
    LEFT_IMAGE,
)
from stereo.image_io import (
    exif_array_orientation,
    find_calibration_images,
    read_rgb,
    validate_capture_conditions,
)


def test_read_rgb(real_capture) -> None:
    """Match Pillow at full resolution, including pixel order and size conventions."""
    image, metadata = real_capture
    with Image.open(LEFT_IMAGE) as source:
        expected = ImageOps.exif_transpose(source).convert("RGB")
        assert metadata["size_original"] == source.size
        assert metadata["size_upright"] == expected.size
        assert metadata["name"] == LEFT_IMAGE.name
        assert image.flags.c_contiguous
        np.testing.assert_array_equal(image, np.asarray(expected), strict=True)


@pytest.mark.parametrize(
    ("orientation", "operation"),
    [
        (1, None),
        (2, Image.Transpose.FLIP_LEFT_RIGHT),
        (3, Image.Transpose.ROTATE_180),
        (4, Image.Transpose.FLIP_TOP_BOTTOM),
        (5, Image.Transpose.TRANSPOSE),
        (6, Image.Transpose.ROTATE_270),
        (7, Image.Transpose.TRANSVERSE),
        (8, Image.Transpose.ROTATE_90),
    ],
)
def test_exif_array_orientation(
    real_rgb: np.ndarray, orientation: int, operation: Image.Transpose | None
) -> None:
    """Use a nonsquare crop so swapping the two spatial axes is observable."""
    crop = real_rgb[:7, :11]
    reference = Image.fromarray(crop)
    if operation is not None:
        reference = reference.transpose(operation)
    np.testing.assert_array_equal(
        exif_array_orientation(crop, orientation), np.asarray(reference)
    )


@pytest.mark.parametrize("orientation", [0, 9])
def test_invalid_exif_orientation(real_rgb: np.ndarray, orientation: int) -> None:
    with pytest.raises(ValueError, match="Invalid EXIF orientation"):
        exif_array_orientation(real_rgb, orientation)


@pytest.fixture
def capture_source(monkeypatch: pytest.MonkeyPatch):
    """Give read_rgb the same open photograph with editable in-memory tags."""
    with Image.open(LEFT_IMAGE) as source:
        monkeypatch.setattr(Image, "open", lambda path: source)
        yield source


def test_read_rgb_rotates_pixels_and_size(capture_source) -> None:
    """The saved dimensions must follow the corrected pixel grid."""
    capture_source.getexif()[ExifTags.Base.Orientation] = 6
    expected = ImageOps.exif_transpose(capture_source).convert("RGB")
    image, metadata = read_rgb(LEFT_IMAGE)
    width, height = metadata["size_original"]
    assert metadata["size_upright"] == (height, width)
    assert image.shape == (width, height, 3)
    assert image.flags.c_contiguous
    assert metadata["orientation_recorded"]
    assert metadata["orientation"] == 6
    np.testing.assert_array_equal(image, np.asarray(expected), strict=True)


def test_capture_tag_precedence_and_zero_values(capture_source) -> None:
    """Prefer the EXIF subdirectory and retain the distinct meanings of zero."""
    capture_exif = capture_source.getexif()
    tags = capture_exif.get_ifd(ExifTags.IFD.Exif)
    capture_exif[ExifTags.Base.FocalLength] = 10
    tags[ExifTags.Base.FocalLength] = 0
    tags[ExifTags.Base.FocalLengthIn35mmFilm] = 0
    tags.pop(ExifTags.Base.DigitalZoomRatio, None)
    capture_exif[ExifTags.Base.DigitalZoomRatio] = 0

    _, metadata = read_rgb(LEFT_IMAGE)
    assert metadata["focal_length_mm"] is None
    assert metadata["focal_length_35mm"] is None
    assert metadata["digital_zoom_ratio"] == 1.0


@pytest.mark.parametrize(
    ("tag", "value"),
    [
        (ExifTags.Base.FocalLength, "invalid"),
        (ExifTags.Base.FocalLength, -1),
        (ExifTags.Base.FocalLengthIn35mmFilm, np.inf),
        (ExifTags.Base.DigitalZoomRatio, np.nan),
    ],
)
def test_invalid_capture_tag(capture_source, tag, value) -> None:
    """An invalid recorded value must not disappear behind a valid main tag."""
    capture_exif = capture_source.getexif()
    capture_exif[tag] = 1
    capture_exif.get_ifd(ExifTags.IFD.Exif)[tag] = value
    with pytest.raises(ValueError, match=rf"{LEFT_IMAGE.name}.*{tag.name}"):
        read_rgb(LEFT_IMAGE)


def test_missing_capture_tags(capture_source) -> None:
    """Missing orientation, focal length and zoom must each reach the report."""
    capture_exif = capture_source.getexif()
    capture_exif.pop(ExifTags.Base.Orientation, None)
    tags = capture_exif.get_ifd(ExifTags.IFD.Exif)
    for tag in (ExifTags.Base.FocalLength, ExifTags.Base.DigitalZoomRatio):
        tags.pop(tag, None)
        capture_exif.pop(tag, None)

    _, metadata = read_rgb(LEFT_IMAGE)
    assert metadata["orientation"] == 1
    assert not metadata["orientation_recorded"]
    assert metadata["focal_length_mm"] is None
    assert metadata["digital_zoom_ratio"] is None

    warnings = validate_capture_conditions(
        [metadata],
        focal_length_tolerance_mm=FOCAL_LENGTH_TOLERANCE_MM,
        digital_zoom_tolerance=DIGITAL_ZOOM_TOLERANCE,
    )
    for field in ("focal_length_mm", "digital_zoom_ratio", "orientation"):
        assert any(LEFT_IMAGE.name in msg and field in msg for msg in warnings)


@pytest.mark.parametrize(
    ("field", "first", "second"),
    [
        ("lens_model", "lens_a", "lens_b"),
        ("orientation", 1, 6),
        ("focal_length_35mm", 26, 27),
        ("focal_length_mm", 4.0, 5.0),
        ("digital_zoom_ratio", 1.0, 2.0),
    ],
)
def test_capture_mismatch(real_capture, field, first, second) -> None:
    """Check each field even when all other known values agree."""
    _, metadata = real_capture
    left = {**metadata, field: first}
    right = {**metadata, field: second}
    with pytest.raises(ValueError, match=field):
        validate_capture_conditions(
            [left, right],
            focal_length_tolerance_mm=FOCAL_LENGTH_TOLERANCE_MM,
            digital_zoom_tolerance=DIGITAL_ZOOM_TOLERANCE,
        )


def test_capture_tolerance_boundary(real_capture) -> None:
    """Accept equality and compare the full range across nonadjacent captures."""
    _, metadata = real_capture
    captures = [
        dict(metadata, focal_length_mm=focal, digital_zoom_ratio=zoom)
        for focal, zoom in [(4.0, 1.0), (4.25, 1.0625), (4.5, 1.125)]
    ]
    validate_capture_conditions(
        captures, focal_length_tolerance_mm=0.5, digital_zoom_tolerance=0.125
    )
    captures[-1]["focal_length_mm"] = np.nextafter(4.5, np.inf)
    with pytest.raises(ValueError, match="focal_length_mm"):
        validate_capture_conditions(
            captures, focal_length_tolerance_mm=0.5, digital_zoom_tolerance=0.125
        )


@pytest.mark.parametrize("tolerance", [-1.0, np.inf, np.nan])
def test_invalid_capture_tolerance(real_capture, tolerance: float) -> None:
    _, metadata = real_capture
    with pytest.raises(ValueError, match="digital_zoom_ratio"):
        validate_capture_conditions(
            [metadata], focal_length_tolerance_mm=0.5, digital_zoom_tolerance=tolerance
        )


def test_find_calibration_images(tmp_path: Path) -> None:
    """Select only images at the top level and return them in filename order."""
    for name in ("c.JPG", "a.jpeg", "b.PnG", "notes.txt"):
        (tmp_path / name).symlink_to(LEFT_IMAGE)
    subdirectory = tmp_path / "archive.jpg"
    subdirectory.mkdir()
    (subdirectory / "nested.jpg").symlink_to(LEFT_IMAGE)

    paths = find_calibration_images(tmp_path)
    assert [path.name for path in paths] == ["a.jpeg", "b.PnG", "c.JPG"]


def test_read_missing_image(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_rgb(tmp_path / "missing.jpg")


def test_empty_calibration_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        find_calibration_images(tmp_path)
