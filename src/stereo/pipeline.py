"""Run calibrated dense stereo from captured JPEGs to evaluated metric point clouds."""

import multiprocessing
import os
import resource
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from . import config
from .calibration.checkerboard import board_object_points, detect_board
from .calibration.extrinsic import epipolar_matrices, estimate_pose, relative_pose
from .calibration.session import calibrate_dataset
from .config import Settings
from .evaluation.comparison import compare_board_corners, compare_methods
from .evaluation.metrics import error_metrics
from .evaluation.reprojection import compute_reprojection_errors
from .experiment import record_inputs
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
from .visualization.export import save_json, save_reconstruction
from .visualization.plot import plot_reprojection


def _board_poses(captures, K, distortion):
    """Estimate the two camera poses in the same fixed board frame."""
    board = board_object_points(config.BOARD_INNER, config.SQUARE_SIZE_MM)
    measured, poses = [], []
    for rgb, metadata in captures:
        corners = detect_board(
            rgb,
            config.BOARD_INNER,
            min_contrast=config.BOARD_MIN_CONTRAST,
            refine_subpixel=config.BOARD_REFINE_SUBPIXEL,
        )
        if corners is None:
            raise ValueError(f"No fixed board detected in {metadata['name']}.")
        poses.append(estimate_pose(board, corners, K, distortion))
        measured.append(corners)

    rotations, translations = zip(*poses, strict=True)
    _, pose_errors = compute_reprojection_errors(
        [board, board], measured, K, distortion, rotations, translations
    )
    return measured, poses, pose_errors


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
    measured, poses, pose_errors = _board_poses(captures, K, distortion)
    rotation, translation = relative_pose(*poses)
    left_rotation, right_rotation, baseline = rectifying_rotations(
        rotation, translation
    )
    # Both inputs share intrinsics and resolution; retaining K gives both
    # parallel cameras the same focal lengths and principal point.
    rectified_K = K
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
            "rotation_world_to_camera": [R for R, _ in poses],
            "translation_world_to_camera_mm": [t for _, t in poses],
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


def _search_ranges(focal_baseline, width, observed, depth_mm):
    """Return inclusive integer disparities and the depths they represent (15.39)."""
    # Only the explicit board experiment derives limits from observed corners.
    if depth_mm is None:
        limits = (
            max(1, int(np.floor(observed.min())) - config.BOARD_MARGIN_PX),
            min(width - 1, int(np.ceil(observed.max())) + config.BOARD_MARGIN_PX),
        )
        if limits[0] > limits[1]:
            raise ValueError("No board disparities inside the common image width.")
    else:
        limits = disparity_range(focal_baseline, depth_mm, width)
    return {
        "disparity": limits,
        "depth": (focal_baseline / limits[1], focal_baseline / limits[0]),
    }


def _load_references(paths, shape):
    references = {}
    for name, path in paths.items():
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        if values.shape != shape:
            raise ValueError(
                f"{name} reference must use the rectified left pixel grid."
            )
        references[name] = values
    return references


def _check_volume_space(output, methods, pixels, limits):
    """SGM also stores partial sums. Methods and directions run serially."""
    volumes = 2 if "sgm" in methods else int("graphcut" in methods)
    if not volumes:
        return
    candidates = limits[1] - limits[0] + 1
    required = volumes * pixels * candidates * np.dtype(np.int32).itemsize
    print(f"Temporary matching volumes: {required / 1e9:.2f} GB", flush=True)
    if shutil.disk_usage(output).free < required:
        raise OSError("Insufficient space for matching volumes. Narrow --depth-mm.")


def _run_worker(function, *args):
    """Use a fresh process so peak RSS covers only this matching task."""
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as executor:
        return executor.submit(function, *args).result()


def _estimate_ssd(scratch, gray, masks, limits, window):
    """Time the joint search, including its on-the-fly window costs."""
    started = time.perf_counter()
    left, right = stereo_ssd(*gray, *masks, limits, window)
    elapsed = time.perf_counter() - started
    np.save(scratch / "left.npy", left)
    np.save(scratch / "right.npy", right)
    return elapsed, _peak_rss_bytes()


def _estimate_method(method, scratch, shape, side, limits, settings):
    """Measure each direction/method in a fresh process, including its mapped pages."""
    costs = np.memmap(scratch / "costs.bin", dtype=np.int32, mode="r", shape=shape)
    started = time.perf_counter()
    history = None
    if method == "sgm":
        area = settings.window**2
        labels = sgm_labels(
            costs,
            settings.p1_per_pixel * area,
            settings.p2_per_pixel * area,
            scratch / "aggregation.bin",
        )
        (scratch / "aggregation.bin").unlink()
    else:
        gray = np.load(scratch / "gray.npy", mmap_mode="r")
        labels, history = graphcut_labels(
            costs, gray, settings.potts_per_pixel, settings.max_sweeps
        )
    elapsed = time.perf_counter() - started
    np.save(scratch / f"{side}.npy", disparity_pixels(labels, limits[0]))
    return elapsed, _peak_rss_bytes(), history


def _match_direction(method, scratch, gray, masks, side, limits, settings):
    """Build one directional volume, then measure optimization separately."""
    print(f"{side}: {method}", flush=True)
    i = 0 if side == "left" else 1
    # Eq. (15.41) uses a single-pixel data term, independent of the SSD window.
    window = 1 if method == "graphcut" else settings.window
    if method == "graphcut":
        np.save(scratch / "gray.npy", gray[i])
    started = time.perf_counter()
    costs = build_cost_volume(
        gray[i],
        gray[1 - i],
        masks[i],
        masks[1 - i],
        limits,
        window,
        1 if side == "left" else -1,
        scratch / "costs.bin",
    )
    shape = costs.shape
    del costs
    cost_seconds = time.perf_counter() - started
    elapsed, peak, history = _run_worker(
        _estimate_method, method, scratch, shape, side, limits, settings
    )
    (scratch / "costs.bin").unlink()
    return cost_seconds, elapsed, peak, history


def _match_pair(method, scratch, gray, masks, limits, settings):
    """Estimate both maps, then check the left disparities against the right."""
    histories = {}
    cost_seconds = 0.0
    if method == "ssd":
        print("left and right: ssd", flush=True)
        matching_seconds, peak = _run_worker(
            _estimate_ssd, scratch, gray, masks, limits, settings.window
        )
    else:
        matching_seconds = 0.0
        peak = 0
        for side in ("left", "right"):
            cost, elapsed, rss, history = _match_direction(
                method, scratch, gray, masks, side, limits, settings
            )
            cost_seconds += cost
            matching_seconds += elapsed
            peak = max(peak, rss)
            if history is not None:
                histories[side] = history

    left = np.load(scratch / "left.npy", mmap_mode="r")
    right = np.load(scratch / "right.npy", mmap_mode="r")
    disparity = consistent_disparity(left, right, settings.lr_tolerance_px)
    valid_count = int(np.count_nonzero(np.isfinite(disparity)))
    row = {
        "method": method,
        "valid_pixels": valid_count,
        "total_pixels": disparity.size,
        "valid_fraction": valid_count / disparity.size,
        "matching_seconds": matching_seconds,
        "cost_seconds": cost_seconds,
        "peak_worker_rss_bytes": peak,
    }
    return disparity, row, histories


def _compute(
    output: Path, settings: Settings, reference_paths: dict[str, Path]
) -> None:
    metadata = record_inputs(output, reference_paths)
    images, masks, K, baseline, observed = _prepare_pair(output)
    height, width = masks[0].shape
    ranges = _search_ranges(K[0, 0] * baseline, width, observed, settings.depth_mm)
    limits = ranges["disparity"]
    print(f"Image {width} x {height}; disparity {limits} px", flush=True)
    references = _load_references(reference_paths, (height, width))
    _check_volume_space(output, settings.methods, height * width, limits)

    gray = [np.rint(rgb_to_gray(image)).astype(np.uint8) for image in images]
    rows = []
    for method in settings.methods:
        with tempfile.TemporaryDirectory(dir=output, prefix="work-") as temporary:
            disparity, row, histories = _match_pair(
                method, Path(temporary), gray, masks, limits, settings
            )
        depth = disparity_to_depth(disparity, K[0, 0], baseline)
        folder = output / method
        save_reconstruction(folder, disparity, depth, images[0], K, ranges)
        if histories:
            save_json(folder / "energy.json", histories)
        rows.append(row)

    compare_methods(output, rows, ranges, references)
    compare_board_corners(output, settings.methods)
    save_json(
        output / "experiment.json",
        {
            "settings": vars(settings),
            "disparity_range_px": limits,
            "represented_depth_mm": ranges["depth"],
            "reference_paths": {
                name: str(path) for name, path in reference_paths.items()
            },
            "peak_parent_rss_bytes": _peak_rss_bytes(),
            **metadata,
        },
    )


def run_reconstruction(
    output: Path,
    settings: Settings | None = None,
    reference_paths: dict[str, Path] | None = None,
) -> None:
    """Run calibration, matching and evaluation in a new directory.

    Parameters
    ----------
    output : Path
        Destination published only after all methods and evaluations succeed.
    settings : Settings, optional
        Matching methods, search interval and penalties.
    reference_paths : dict, optional
        Rectified left (H, W) NPY maps keyed by disparity (px) or depth (mm).
        Use NaN for missing measurements.

    Raises
    ------
    FileExistsError
        If the destination already exists.
    ValueError
        If a reference name or grid does not match the experiment.
    """
    references = {name: Path(path) for name, path in (reference_paths or {}).items()}
    if references.keys() - {"depth", "disparity"}:
        raise ValueError("Reference keys must be depth or disparity.")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new experiment output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".stereo-") as temp:
        run = Path(temp) / "experiment"
        run.mkdir()
        _compute(run, settings if settings is not None else Settings(), references)
        os.rename(run, output)
    print(f"Results: {output}", flush=True)
