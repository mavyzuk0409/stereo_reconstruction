"""Error metrics on explicitly valid observations."""

import numpy as np


def error_metrics(
    estimate: np.ndarray, reference: np.ndarray, threshold: float | None = None
) -> dict:
    """Compute MAE, RMSE and optional bad fraction over finite paired samples."""
    if estimate.shape != reference.shape:
        raise ValueError(
            "Reference and estimate must have the same shape and coordinates."
        )
    mask = np.isfinite(estimate) & np.isfinite(reference)
    errors = np.subtract(estimate[mask], reference[mask], dtype=np.float64)
    result = {"count": len(errors), "mae": None, "rmse": None}
    if len(errors):
        result.update(
            mae=float(np.mean(np.abs(errors))), rmse=float(np.sqrt(np.mean(errors**2)))
        )
    if threshold is not None:
        result["bad_fraction"] = (
            float(np.mean(np.abs(errors) > threshold)) if len(errors) else None
        )
    return result
