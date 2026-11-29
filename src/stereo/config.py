"""Define paths and experimental parameters."""

from pathlib import Path

# Directory paths
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
CALIB_DIR = DATA_DIR / "calibration"
STEREO_DIR = DATA_DIR / "stereo"
OUTPUT_DIR = ROOT / "output"

# Stereo image paths
LEFT_IMAGE = STEREO_DIR / "view1.JPG"
RIGHT_IMAGE = STEREO_DIR / "view2.JPG"

# Checkerboard geometry
BOARD_INNER = (9, 6)
SQUARE_SIZE_MM = 25.0

# Checkerboard orientation and corner refinement
BOARD_MIN_CONTRAST = 12.0
BOARD_REFINE_SUBPIXEL = True

# Capture cnsistency thresholds
FOCAL_LENGHTH_TOLERANCE_MM = 0.5
DIGITAL_ZOOM_TOLERANCE = 0.01

# Minimum number of valid calibration views
MIN_CALIBRATION_VIEWS = 5