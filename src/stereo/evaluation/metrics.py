"""Evaluate finite estimate/reference pairs on an explicit sample set."""

import numpy as np


def error_metrics(
    estimate: np.ndarray,
    reference: np.ndarray,
    threshold: float | None = None,
    *,
    mask: np.ndarray | None = None,
) -> dict:
    """Measure errors on corresponding finite samples.

    Parameters
    ----------
    estimate, reference : ndarray
        Same shape, coordinate system and units. Nonfinite values are missing.
    threshold : float, optional
        Nonnegative finite absolute error limit in the input units.
    mask : ndarray of bool, optional
        Select a subset of the same shape, e.g. pixels valid for every method.

    Returns
    -------
    dict
        Pair count, MAE and RMSE in input units and, if requested, the fraction
        strictly above the limit. Errors are None when no pair is available.

    Raises
    ------
    ValueError
        If the sample grids, mask or threshold are invalid.
    """
    if estimate.shape != reference.shape:
        raise ValueError("Reference and estimate must have the same shape.")
    if threshold is not None and (not np.isfinite(threshold) or threshold < 0):
        raise ValueError("The threshold must be finite and nonnegative.")

    valid = np.isfinite(estimate) & np.isfinite(reference)
    if mask is not None:
        if mask.shape != estimate.shape or mask.dtype != np.bool_:
            raise ValueError("Expected a boolean mask on the same sample grid.")
        valid &= mask

    # Subtract in float64 before taking the magnitude, including uint inputs.
    errors = np.subtract(estimate[valid], reference[valid], dtype=np.float64)
    np.abs(errors, out=errors)
    count = errors.size
    result = {
        "count": count,
        "mae": float(errors.mean()) if count else None,
        "rmse": float(np.sqrt(np.mean(errors**2))) if count else None,
    }
    if threshold is not None:
        result["bad_fraction"] = float(np.mean(errors > threshold)) if count else None
    return result
