"""Compare stereo methods on their own valid samples and on common support."""

import csv
import json
from pathlib import Path

import numpy as np

from ..geometry.pointcloud import backproject, to_world
from ..visualization.plot import plot_comparison
from .metrics import error_metrics


def _write_rows(path: Path, rows: list[dict]) -> None:
    """Leave undefined measurements blank in CSV."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _common_valid(maps: dict[str, np.ndarray]) -> np.ndarray:
    """Intersect masks without stacking full-resolution images."""
    shape = next(iter(maps.values())).shape
    common = np.ones(shape, dtype=bool)
    for values in maps.values():
        if values.shape != shape:
            raise ValueError("All methods must use the same rectified image grid.")
        common &= np.isfinite(values)
    return common


def compare_methods(
    output: Path, rows: list[dict], ranges: dict, references: dict
) -> None:
    """Save comparison plots and evaluate aligned maps on the left image grid.

    Parameters
    ----------
    output : Path
        Experiment directory with a disparity.npy and depth.npy per method.
    rows : list of dict
        Per-method timing and coverage records, extended with error metrics.
    ranges : dict
        Common display limits for disparity (px) and depth (mm).
    references : dict
        Optional reference arrays (H, W) in the same units. Missing references
        yield zero paired samples and blank error fields.
    """
    folder = output / "comparison"
    folder.mkdir()
    for quantity, unit in (("disparity", "px"), ("depth", "mm")):
        paths = {
            row["method"]: output / row["method"] / f"{quantity}.npy" for row in rows
        }
        maps = {name: np.load(path, mmap_mode="r") for name, path in paths.items()}
        common = _common_valid(maps)
        plot_comparison(
            folder / f"{quantity}_comparison.png", paths, ranges[quantity], quantity
        )
        reference = references.get(quantity)
        threshold = 1.0 if quantity == "disparity" else None
        common_count = int(np.count_nonzero(common))
        for row in rows:
            if quantity == "disparity":
                row["common_valid_pixels"] = common_count
                row["common_valid_fraction"] = common_count / common.size

            for prefix, mask in (("", None), ("common_", common)):
                result = {"count": 0, "mae": None, "rmse": None}
                if reference is not None:
                    result = error_metrics(
                        maps[row["method"]], reference, threshold, mask=mask
                    )
                key = prefix + quantity
                row[f"{key}_reference_count"] = result["count"]
                row[f"{key}_mae_{unit}"] = result["mae"]
                row[f"{key}_rmse_{unit}"] = result["rmse"]
                if quantity == "disparity":
                    row[f"{key}_bad_fraction_gt_1px"] = result.get("bad_fraction")
    _write_rows(folder / "metrics.csv", rows)


def _corner_samples(output, methods, left, right):
    """Sample every method at the same in-bounds left corner coordinates."""
    maps = {}
    for method in methods:
        folder = output / method
        maps[method] = (
            np.load(folder / "disparity.npy", mmap_mode="r"),
            np.load(folder / "depth.npy", mmap_mode="r"),
        )
    h, w = maps[methods[0]][0].shape
    u, v = np.rint(left).T
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    inside &= np.isfinite(right).all(axis=1) & (left[:, 0] > right[:, 0])
    u, v = u[inside].astype(np.intp), v[inside].astype(np.intp)
    reference = left[inside, 0] - right[inside, 0]

    # Keep the same corner order for every method, including missing matches.
    samples = {}
    for method, (disparity, depth) in maps.items():
        if depth.shape != (h, w) or disparity.shape != (h, w):
            raise ValueError(
                "All depth and disparity maps must use the same pixel grid."
            )
        d = disparity[v, u].astype(np.float64)
        z = depth[v, u].astype(np.float64)
        valid = np.isfinite(d)
        if not np.array_equal(valid, np.isfinite(z)) or np.any(
            (d[valid] <= 0) | (z[valid] <= 0)
        ):
            raise ValueError(
                "Expected paired positive disparities and depths at corners."
            )
        samples[method] = (d, z)
    return u, v, reference, samples


def _board_metrics(disparity, reference, depth_error, plane_error, valid):
    """Separate the axial effect of disparity from normal distance to the board."""
    errors = error_metrics(disparity, reference, 1.0, mask=valid)
    count = errors["count"]
    depth_rmse = plane_rmse = None
    if count:
        depth_rmse = float(np.sqrt(np.mean(depth_error[valid] ** 2)))
        plane_rmse = float(np.sqrt(np.mean(plane_error[valid] ** 2)))
    return {
        "valid_corners": count,
        "mae_px": errors["mae"],
        "rmse_px": errors["rmse"],
        "bad_fraction_gt_1px": errors["bad_fraction"],
        "depth_from_disparity_rmse_mm": depth_rmse,
        "plane_rmse_mm": plane_rmse,
    }


def compare_board_corners(output: Path, methods: tuple[str, ...]) -> None:
    """Evaluate the observed corners in one experiment's board frame.

    Parameters
    ----------
    output : Path
        Experiment with rectified observations, poses, and left disparity and
        depth maps. The same corners were used to estimate the camera poses.
    methods : tuple of str
        Methods to include in the intersection of valid corner indices.
    """
    extrinsic = json.loads((output / "calibration/extrinsic.json").read_text())
    left, right = np.asarray(extrinsic["rectified_corners_px"], dtype=np.float64)
    u, v, reference, samples = _corner_samples(output, methods, left, right)
    common = _common_valid({name: d for name, (d, _) in samples.items()})

    K = np.asarray(extrinsic["rectified_K"])
    scale = K[0, 0] * extrinsic["baseline_mm"]
    rect = np.asarray(extrinsic["rectifying_rotations"][0])
    rotation = rect @ extrinsic["rotation_world_to_camera"][0]
    translation = rect @ extrinsic["translation_world_to_camera_mm"][0]

    rows = []
    for method, (d, z) in samples.items():
        valid = np.isfinite(d)
        # Exact difference of Eq. (15.39) at the estimated and observed
        # disparities. Keep the sign and avoid subtracting similar depths.
        depth_error = np.full(len(d), np.nan)
        depth_error[valid] = (
            -scale * (d[valid] - reference[valid]) / (d[valid] * reference[valid])
        )
        # The measured board defines Z_world = 0. Do not refit it to the cloud.
        points = backproject(u[valid], v[valid], z[valid], K)
        plane_error = np.full(len(d), np.nan)
        plane_error[valid] = to_world(points, rotation, translation)[:, 2]

        row = {"method": method, "observed_corners": len(left)}
        for prefix, mask in (("", valid), ("common_", common)):
            metrics = _board_metrics(d, reference, depth_error, plane_error, mask)
            row.update({prefix + key: value for key, value in metrics.items()})
        rows.append(row)
    _write_rows(output / "comparison/board_correspondences.csv", rows)
