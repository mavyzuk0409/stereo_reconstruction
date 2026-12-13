"""Select integer disparities for parallel stereo, Eq. (15.39)."""

import numpy as np


def disparity_range(
    focal_baseline: float, depth_mm: tuple[float, float], width: int
) -> tuple[int, int]:
    """Find the inclusive disparity interval for a closed depth interval.

    Parameters
    ----------
    focal_baseline : float
        Horizontal focal length in pixels times baseline in mm.
    depth_mm : tuple[float, float]
        Nearest and farthest allowed depths in mm.
    width : int
        Rectified image width in pixels.

    Returns
    -------
    tuple[int, int]
        Smallest and largest admissible positive integer disparity in pixels.

    Raises
    ------
    ValueError
        If the camera scale or depths are invalid or no disparity fits.
    """
    near, far = depth_mm
    if not np.isfinite(focal_baseline) or focal_baseline <= 0:
        raise ValueError("Expected a finite positive focal-baseline product.")
    if not 0 < near <= far < np.inf:
        raise ValueError("Expected finite positive depths in near-to-far order.")

    # Z = fx b / d decreases monotonically. Test the integer grid directly:
    # inverting a rounded endpoint again can exclude it, e.g. 1000 / (1000 / 15).
    disparities = np.arange(1, width)
    depths = focal_baseline / disparities
    allowed = disparities[(near <= depths) & (depths <= far)]
    if not allowed.size:
        raise ValueError(
            "Depth interval contains no observable positive integer disparity."
        )
    return int(allowed[0]), int(allowed[-1])
