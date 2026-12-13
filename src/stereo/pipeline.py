"""Run calibrated dense stereo from captured JPEGs to evaluated metric point clouds."""

import multiprocessing
import os
import platform
import resource
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

from . import config
from .calibration.checkerboard import board_object_points, detect_board
from .calibration.extrinsic import epipolar_matrices, estimate_pose, relative_pose
from .calibration.session import calibrate_dataset
from .evaluation.comparison import compare_board_corners, compare_methods
from .evaluation.metrics import error_metrics
from .evaluation.reprojection import project_points
from .geometry.depth import disparity_to_depth
from .geometry.rectification import rectify_image, rectify_points, rectifying_rotations
from .image_io import read_rgb
from .image_processing import rgb_to_gray
from .matching.consistency import consistent_disparity
from .matching.cost import build_cost_volume
from .matching.disparity_range import disparity_range
from .matching.graphcut import graphcut_labels
from .matching.sgm import sgm_labels
from .matching.ssd import disparity_pixels, stereo_ssd
from .visualization.export import save_json, write_ply
from .visualization.plot import plot_reprojection, save_map


@dataclass(frozen=True)
class Settings:
    """Parameters in pixel, intensity and millimetre units."""

    methods: tuple[str, ...] = ("ssd",)
    window: int = 5
    depth_mm: tuple[float, float] | None = (750.0, 10_000.0)
    lr_tolerance_px: float = 1
    max_sweeps: int = 2
    p1_per_pixel: int = 8
    p2_per_pixel: int = 64
    potts_per_pixel: int = 16


def _prepare_pair(output: Path) -> tuple:
    """Calibrate, recover the baseline, and measure rectification on observed corners."""
    calibration = output / "calibration"
    calibration.mkdir()
    rectification = output / "rectification"
    rectification.mkdir()
    captures = [read_rgb(path) for path in (config.LEFT_IMAGE, config.RIGHT_IMAGE)]
    K, distortion, intrinsic = calibrate_dataset([metadata for _, metadata in captures])
    save_json(calibration / "intrinsic.json", intrinsic)
    plot_reprojection(
        calibration / "reprojection_errors.png",
        [v["name"] for v in intrinsic["accepted_views"]],
        intrinsic["per_view_rmse_px"],
    )
    board = board_object_points(config.BOARD_INNER, config.SQUARE_SIZE_MM)
    measured, poses, pose_errors = [], [], []
    for rgb, metadata in captures:
        corners = detect_board(
            rgb,
            config.BOARD_INNER,
            min_contrast=config.BOARD_MIN_CONTRAST,
            refine_subpixel=config.BOARD_REFINE_SUBPIXEL,
        )
        if corners is None:
            raise ValueError(f"No fixed board detected in {metadata['name']}.")
        pose = estimate_pose(board, corners, K, distortion)
        predicted = project_points(board, K, distortion, *pose)
        pose_errors.append(
            float(np.sqrt(np.mean(np.sum((predicted - corners) ** 2, axis=1))))
        )
        poses.append(pose)
        measured.append(corners)

    rotation, translation = relative_pose(*poses)
    left_rotation, right_rotation, baseline = rectifying_rotations(
        rotation, translation
    )
    # Both inputs share intrinsics and resolution; retaining K gives both
    # parallel cameras the same focal lengths and principal point.
    rectified_K = K.copy()
    rectified, masks, corners_rect = [], [], []
    for (rgb, _), corners, rot, side in zip(
        captures,
        measured,
        (left_rotation, right_rotation),
        ("left", "right"),
        strict=True,
    ):
        image, valid = rectify_image(rgb, K, distortion, rot, rectified_K)
        rectified.append(image)
        masks.append(valid)
        corners_rect.append(rectify_points(corners, K, distortion, rot, rectified_K))
        Image.fromarray(image).save(
            rectification / f"{side}_rectified.png", compress_level=1
        )
        Image.fromarray(valid).save(rectification / f"{side}_valid.png")
    left, right = corners_rect
    vertical = error_metrics(left[:, 1], right[:, 1])
    sparse_disparity = left[:, 0] - right[:, 0]
    if np.min(sparse_disparity) <= 0:
        raise ValueError(
            "Observed board disparities must be positive after rectification."
        )
    essential, fundamental = epipolar_matrices(rotation, translation, K, K)
    save_json(
        calibration / "extrinsic.json",
        {
            "rotation_world_to_camera": [p[0] for p in poses],
            "translation_world_to_camera_mm": [p[1] for p in poses],
            "board_pose_rmse_px": pose_errors,
            "R21": rotation,
            "t21_mm": translation,
            "E": essential,
            "F": fundamental,
            "baseline_mm": baseline,
            "rectifying_rotations": [left_rotation, right_rotation],
            "rectified_K": rectified_K,
            "measured_corners_px": measured,
            "rectified_corners_px": corners_rect,
            "vertical_residual_px": left[:, 1] - right[:, 1],
            "vertical_error_px": vertical,
        },
    )
    print(
        f"Baseline {baseline:.3f} mm; vertical RMSE {vertical['rmse']:.3f} px",
        flush=True,
    )
    return rectified, masks, rectified_K, baseline, sparse_disparity


def _peak_rss_bytes() -> int:
    """Read the process high-water mark in bytes (macOS or Linux)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _estimate_ssd(scratch, gray, masks, limits, window):
    """Time the joint search, including its on-the-fly window costs."""
    started = time.perf_counter()
    left, right = stereo_ssd(*gray, *masks, limits, window)
    elapsed = time.perf_counter() - started
    np.save(scratch / "left_ssd.npy", left)
    np.save(scratch / "right_ssd.npy", right)
    return elapsed, _peak_rss_bytes()


def _estimate_method(method, scratch, shape, side, limits, settings):
    """Measure each direction/method in a fresh process, including its mapped pages."""
    costs = np.memmap(scratch / "costs.bin", dtype=np.int32, mode="r", shape=shape)
    area = settings.window**2
    started = time.perf_counter()
    history = None
    if method == "sgm":
        labels = sgm_labels(
            costs,
            settings.p1_per_pixel * area,
            settings.p2_per_pixel * area,
            scratch / "aggregation.bin",
        )
        (scratch / "aggregation.bin").unlink()
    else:
        gray = np.load(scratch / f"{side}_gray.npy", mmap_mode="r")
        labels, history = graphcut_labels(
            costs, gray, settings.potts_per_pixel, settings.max_sweeps
        )
    elapsed = time.perf_counter() - started
    np.save(scratch / f"{side}_{method}.npy", disparity_pixels(labels, limits[0]))
    return elapsed, _peak_rss_bytes(), history


def _match_direction(
    scratch, gray, masks, direction, limits, settings, timings, histories
):
    """Build window costs for SGM and pixel costs for Eq. (15.41)."""
    side = "left" if direction == 1 else "right"
    i = 0 if direction == 1 else 1
    if "graphcut" in settings.methods:
        np.save(scratch / f"{side}_gray.npy", gray[i])
    for method in settings.methods:
        if method == "ssd":
            continue
        window = 1 if method == "graphcut" else settings.window
        started = time.perf_counter()
        costs = build_cost_volume(
            gray[i],
            gray[1 - i],
            masks[i],
            masks[1 - i],
            limits,
            window,
            direction,
            scratch / "costs.bin",
        )
        shape = costs.shape
        del costs
        cost_seconds = time.perf_counter() - started
        print(f"{side}: {method}", flush=True)
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as executor:
            elapsed, peak, history = executor.submit(
                _estimate_method, method, scratch, shape, side, limits, settings
            ).result()
        timings[method]["matching_seconds"] += elapsed
        timings[method]["cost_seconds"] += cost_seconds
        timings[method]["peak_worker_rss_bytes"] = max(
            timings[method]["peak_worker_rss_bytes"], peak
        )
        if history is not None:
            histories[side] = history
        (scratch / "costs.bin").unlink()


def _compute(output, settings, reference_paths):
    images, masks, K, baseline, observed = _prepare_pair(output)
    focal_baseline = K[0, 0] * baseline
    height, width = masks[0].shape
    # Only the explicit board experiment derives limits from observed corners.
    if settings.depth_mm is None:
        limits = (
            max(1, int(np.floor(observed.min())) - 2),
            min(width - 1, int(np.ceil(observed.max())) + 2),
        )
    else:
        limits = disparity_range(focal_baseline, settings.depth_mm, width)
    if limits[0] > limits[1]:
        raise ValueError("No disparities inside the common image width.")
    ranges = {
        "disparity": limits,
        "depth": (focal_baseline / limits[1], focal_baseline / limits[0]),
    }
    print(f"Image {width} x {height}; disparity {limits} px", flush=True)
    references = {}
    for name, path in reference_paths.items():
        reference = np.load(path, mmap_mode="r", allow_pickle=False)
        if reference.shape != (height, width):
            raise ValueError(
                f"{name} reference must use the rectified left pixel grid."
            )
        references[name] = reference
    gray = [np.rint(rgb_to_gray(image)).astype(np.uint8) for image in images]
    timings = {
        name: {"matching_seconds": 0.0, "cost_seconds": 0.0, "peak_worker_rss_bytes": 0}
        for name in settings.methods
    }
    histories = {}
    rows = []
    with tempfile.TemporaryDirectory(dir=output, prefix="work-") as temporary:
        scratch = Path(temporary)
        # SGM stores one cost volume and one partial sum. Graph cut reuses
        # the scratch space later. The bidirectional SSD search needs neither.
        volume_count = (
            2 if "sgm" in settings.methods else int("graphcut" in settings.methods)
        )
        volume_bytes = height * width * (limits[1] - limits[0] + 1) * 4
        required = volume_count * volume_bytes
        if required:
            print(f"Temporary matching volumes: {required / 1e9:.2f} GB", flush=True)
            if shutil.disk_usage(scratch).free < required:
                raise OSError(
                    "Insufficient space for matching volumes. Narrow --depth-mm."
                )
        if "ssd" in settings.methods:
            print("left and right: ssd", flush=True)
            with ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn")
            ) as executor:
                elapsed, peak = executor.submit(
                    _estimate_ssd, scratch, gray, masks, limits, settings.window
                ).result()
            timings["ssd"]["matching_seconds"] = elapsed
            timings["ssd"]["peak_worker_rss_bytes"] = peak
        for direction in (1, -1):
            _match_direction(
                scratch, gray, masks, direction, limits, settings, timings, histories
            )
        for name in settings.methods:
            folder = output / name
            folder.mkdir()
            left, right = [
                np.load(scratch / f"{side}_{name}.npy", mmap_mode="r")
                for side in ("left", "right")
            ]
            disparity = consistent_disparity(left, right, settings.lr_tolerance_px)
            depth = disparity_to_depth(disparity, K[0, 0], baseline)
            for quantity, values in (("disparity", disparity), ("depth", depth)):
                np.save(folder / f"{quantity}.npy", values)
                save_map(folder / f"{quantity}.png", values, ranges[quantity], quantity)
            write_ply(folder / "pointcloud.ply", depth, images[0], K)
            valid_count = int(np.count_nonzero(np.isfinite(disparity)))
            rows.append(
                dict(
                    method=name,
                    valid_pixels=valid_count,
                    total_pixels=height * width,
                    valid_fraction=valid_count / (height * width),
                    **timings[name],
                )
            )
            if name == "graphcut":
                save_json(folder / "energy.json", histories)
    compare_methods(output, rows, ranges, references)
    compare_board_corners(output, settings.methods)
    save_json(
        output / "experiment.json",
        {
            "settings": vars(settings),
            "disparity_range_px": limits,
            "represented_depth_mm": ranges["depth"],
            "reference_paths": {k: str(v) for k, v in reference_paths.items()},
            "peak_parent_rss_bytes": _peak_rss_bytes(),
            "python": platform.python_version(),
            "versions": {
                p: version(p)
                for p in (
                    "numpy",
                    "numba",
                    "opencv-python",
                    "pillow",
                    "matplotlib",
                    "open3d",
                )
            },
        },
    )


def run_reconstruction(
    output: Path, settings: Settings = Settings(), reference_paths: dict | None = None
) -> None:
    """Publish a complete experiment under a new path; clean partial outputs on failure."""
    if (
        not settings.methods
        or len(set(settings.methods)) != len(settings.methods)
        or not set(settings.methods) <= {"ssd", "sgm", "graphcut"}
    ):
        raise ValueError("Select one or more distinct matching methods.")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new experiment output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".stereo-") as temp:
        run = Path(temp) / "experiment"
        run.mkdir()
        _compute(run, settings, reference_paths or {})
        os.rename(run, output)
    print(f"Results: {output}", flush=True)
