"""Paths, capture conditions and matching settings for the stereo experiment."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
CALIB_DIR = DATA_DIR / "calibration"
STEREO_DIR = DATA_DIR / "stereo"
OUTPUT_DIR = ROOT / "output"

LEFT_IMAGE = STEREO_DIR / "view1.JPG"
RIGHT_IMAGE = STEREO_DIR / "view2.JPG"

# Inner corners (columns, rows) on the fixed calibration board.
BOARD_INNER = (9, 6)
SQUARE_SIZE_MM = 25.0

# Checkerboard orientation and corner refinement
BOARD_MIN_CONTRAST = 12.0
BOARD_REFINE_SUBPIXEL = True

# Capture consistency thresholds
FOCAL_LENGTH_TOLERANCE_MM = 0.5
DIGITAL_ZOOM_TOLERANCE = 0.01

MIN_CALIBRATION_VIEWS = 5

METHODS = ("ssd", "sgm", "graphcut")
BOARD_MARGIN_PX = 2


@dataclass(frozen=True)
class Settings:
    """Matching parameters shared by the CLI and Python API.

    depth_mm is the closed near-to-far interval, or None for the board.
    window is the odd SSD/SGM width in pixels. SGM penalties scale with its
    area. Graph cut uses a single pixel and an unscaled Potts penalty.
    """

    methods: tuple[str, ...] = ("ssd",)
    window: int = 5
    depth_mm: tuple[float, float] | None = (750.0, 10_000.0)
    lr_tolerance_px: float = 1
    max_sweeps: int = 2
    p1_per_pixel: int = 8
    p2_per_pixel: int = 64
    potts_per_pixel: int = 16

    def __post_init__(self) -> None:
        methods = set(self.methods)
        if not methods or len(methods) != len(self.methods):
            raise ValueError("Select one or more distinct matching methods.")
        if not methods.issubset(METHODS):
            raise ValueError(f"Supported methods are {METHODS}.")
        if self.depth_mm is not None:
            near, far = self.depth_mm
            if not 0 < near <= far or not isfinite(far):
                raise ValueError(
                    "Expected finite positive depths in near-to-far order."
                )
        if not isfinite(self.lr_tolerance_px) or self.lr_tolerance_px < 0:
            raise ValueError("Disparity tolerance must be finite and nonnegative.")
        if methods.intersection(("ssd", "sgm")) and not (
            1 <= self.window <= 63 and self.window % 2 == 1
        ):
            raise ValueError("Expected an odd window width from 1 to 63 px.")
        if "graphcut" in methods and self.max_sweeps < 1:
            raise ValueError("Graph cut requires at least one sweep.")
