from pathlib import Path

# Project directory
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
CALIB_DIR = DATA_DIR / "calibration"
STEREO_DIR = DATA_DIR / "stereo"

OUTPUT_DIR = ROOT / "output"

# Input stereo images
LEFT_IMAGE = STEREO_DIR / "view1.JPG"
RIGHT_IMAGE = STEREO_DIR / "view2.JPG"

# Checkerboard parameters
BOARD_INNER = (9, 6)
SQUARE_SIZE_MM = 25.0

# Imagev processing parameters
DETECTION_LONG_EDGE = 1800
PROCESS_LONG_EDGE = None
