"""Persist calibrated stereo results on the rectified left image grid."""

import json
from pathlib import Path

import numpy as np

from ..geometry.pointcloud import backproject
from .plot import save_map

# The binary record must match the PLY header, with no padding between vertices.
VERTEX = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])


def _json_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"Cannot encode {type(value).__name__} as JSON.")


def save_json(path: Path, values: dict) -> None:
    """Write UTF-8 experiment metadata, including NumPy arrays and scalars.

    Parameters
    ----------
    path : Path
        Output JSON file.
    values : dict
        Finite numeric data and JSON-compatible metadata.

    Raises
    ------
    ValueError
        If a value is NaN or infinite. Validate before opening the output file.
    """
    text = json.dumps(
        values, indent=2, ensure_ascii=False, allow_nan=False, default=_json_value
    )
    path.write_text(text + "\n", encoding="utf-8")


def write_ply(path: Path, depth: np.ndarray, rgb: np.ndarray, K: np.ndarray) -> None:
    """Write a binary XYZ/RGB point cloud in left-camera coordinates.

    Parameters
    ----------
    path : Path
        Little-endian PLY output. Vertices follow row-major pixel order.
    depth : ndarray, shape (H, W)
        Positive axial depth in mm. Nonfinite samples are omitted.
    rgb : ndarray, shape (H, W, 3)
        Rectified left image, uint8 in RGB order.
    K : ndarray, shape (3, 3)
        Rectified zero-skew intrinsics in pixels.

    Raises
    ------
    ValueError
        If the grids or RGB format disagree, or a finite depth is nonpositive.
    """
    if depth.ndim != 2 or rgb.shape != (*depth.shape, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected depth and uint8 RGB on the same (H, W) grid.")
    valid = np.isfinite(depth)
    if np.any(valid & (depth <= 0)):
        raise ValueError("Finite depth samples must be positive.")

    header = [
        "ply",
        "format binary_little_endian 1.0",
        "comment rectified left camera, millimetres",
        f"element vertex {np.count_nonzero(valid)}",
        *[f"property float {name}" for name in "xyz"],
        *[f"property uchar {name}" for name in ("red", "green", "blue")],
        "end_header",
    ]
    with path.open("wb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        # Bound the temporary float64 coordinates to one strip of valid samples.
        for top in range(0, len(depth), 64):
            v, u = np.nonzero(valid[top : top + 64])
            v += top
            vertices = np.empty(len(v), VERTEX)
            vertices["xyz"] = backproject(u, v, depth[v, u], K)
            vertices["rgb"] = rgb[v, u]
            vertices.tofile(stream)


def save_reconstruction(
    folder: Path,
    disparity: np.ndarray,
    depth: np.ndarray,
    rgb: np.ndarray,
    K: np.ndarray,
    ranges: dict[str, tuple[float, float]],
) -> None:
    """Save the numerical maps, display PNGs and point cloud of one method.

    Parameters
    ----------
    folder : Path
        New directory under the experiment output.
    disparity, depth : ndarray, shape (H, W)
        Positive float maps in px and mm with NaN at the same missing pixels.
    rgb, K : ndarray
        Rectified left RGB and intrinsics as in write_ply.
    ranges : dict
        Shared display limits for disparity (px) and depth (mm).
    """
    if disparity.shape != depth.shape or not np.array_equal(
        np.isnan(disparity), np.isnan(depth)
    ):
        raise ValueError("Disparity and depth must share the same grid and NaN mask.")
    if np.any(disparity <= 0) or np.isinf(disparity).any() or np.isinf(depth).any():
        raise ValueError("Expected positive disparities and depths or NaN.")

    folder.mkdir()
    write_ply(folder / "pointcloud.ply", depth, rgb, K)
    for quantity, values in (("disparity", disparity), ("depth", depth)):
        np.save(folder / f"{quantity}.npy", values, allow_pickle=False)
        save_map(folder / f"{quantity}.png", values, ranges[quantity], quantity)
