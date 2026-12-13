"""Write portable numeric results and a binary RGB point cloud in bounded memory."""

import json
from pathlib import Path

import numpy as np

from ..geometry.pointcloud import backproject


def save_json(path: Path, values: dict) -> None:
    """Serialize NumPy arrays as JSON lists, rejecting nonfinite values."""
    with path.open("w", encoding="utf-8") as stream:
        json.dump(
            values,
            stream,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda value: value.tolist(),
        )
        stream.write("\n")


VERTEX = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])


def write_ply(path: Path, depth: np.ndarray, rgb: np.ndarray, K: np.ndarray) -> None:
    """Export every finite point in rectified left-camera coordinates (mm)."""
    count = np.count_nonzero(np.isfinite(depth))
    header = [
        "ply",
        "format binary_little_endian 1.0",
        "comment rectified left camera, millimetres",
        f"element vertex {count}",
        *[f"property float {name}" for name in "xyz"],
        *[f"property uchar {name}" for name in ("red", "green", "blue")],
        "end_header",
    ]
    with path.open("wb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        for top in range(0, len(depth), 64):
            v, u = np.nonzero(np.isfinite(depth[top : top + 64]))
            v += top
            vertices = np.empty(len(v), VERTEX)
            vertices["xyz"] = backproject(u, v, depth[v, u], K)
            vertices["rgb"] = rgb[v, u]
            vertices.tofile(stream)
