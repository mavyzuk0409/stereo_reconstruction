"""Summarize comparable method outputs and optional registered reference maps."""

import csv
from pathlib import Path

import numpy as np

from ..visualization.plot import plot_comparison
from .metrics import error_metrics


def compare_methods(
    output: Path, rows: list[dict], ranges: dict, references: dict
) -> None:
    """Write a CSV table and disparity/depth panels using identical scales."""
    folder = output / "comparison"
    folder.mkdir()
    for quantity, unit in (("disparity", "px"), ("depth", "mm")):
        maps = {
            row["method"]: output / row["method"] / f"{quantity}.npy" for row in rows
        }
        plot_comparison(
            folder / f"{quantity}_comparison.png", maps, ranges[quantity], quantity
        )
        reference = references.get(quantity)
        for row in rows:
            result = {"count": 0, "mae": None, "rmse": None}
            if reference is not None:
                result = error_metrics(
                    np.load(maps[row["method"]], mmap_mode="r"),
                    reference,
                    1 if quantity == "disparity" else None,
                )
            row.update(
                {
                    f"{quantity}_reference_count": result["count"],
                    f"{quantity}_mae_{unit}": result["mae"],
                    f"{quantity}_rmse_{unit}": result["rmse"],
                }
            )
            if quantity == "disparity":
                row["disparity_bad_fraction_gt_1px"] = result.get("bad_fraction")
    with (folder / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_board_corners(output: Path, methods: tuple[str, ...]) -> None:
    """Evaluate dense disparities at observed corners; these also informed the pose."""
    import json

    extrinsic = json.loads((output / "calibration/extrinsic.json").read_text())
    left, right = np.asarray(extrinsic["rectified_corners_px"])
    reference = left[:, 0] - right[:, 0]
    u, v = np.rint(left).astype(np.int64).T
    with (output / "comparison/board_correspondences.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "method",
                "observed_corners",
                "valid_corners",
                "mae_px",
                "rmse_px",
                "bad_fraction_gt_1px",
            ]
        )
        for method in methods:
            disparity = np.load(output / method / "disparity.npy", mmap_mode="r")
            h, w = disparity.shape
            inside = (u >= 0) & (v >= 0) & (u < w) & (v < h)
            errors = error_metrics(
                disparity[v[inside], u[inside]], reference[inside], 1
            )
            writer.writerow(
                [
                    method,
                    len(left),
                    errors["count"],
                    errors["mae"],
                    errors["rmse"],
                    errors["bad_fraction"],
                ]
            )
