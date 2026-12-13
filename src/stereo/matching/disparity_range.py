"""Choose the integer disparities of the calibrated parallel-camera model."""

import numpy as np


def disparity_range(
    focal_baseline: float, depth_mm: tuple, width: int
) -> tuple[int, int]:
    """Return inclusive positive disparities for depths [near, far] in millimetres."""
    near, far = depth_mm
    if (
        not np.all(np.isfinite([near, far, focal_baseline]))
        or not 0 < near <= far
        or focal_baseline <= 0
    ):
        raise ValueError(
            "Expected finite focal-baseline product and ordered positive depths."
        )
    low = max(1, int(np.ceil(focal_baseline / far)))
    high = min(width - 1, int(np.floor(focal_baseline / near)))
    if high < low:
        raise ValueError(
            "Depth interval contains no observable positive integer disparity."
        )
    return low, high
