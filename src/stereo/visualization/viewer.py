"""Display a colour point cloud produced by this pipeline."""

from pathlib import Path

import numpy as np

from .export import VERTEX


def show_cloud(path: Path, max_points: int = 50_000) -> None:
    """Display an evenly spaced sample of exported vertices in millimetres."""
    import matplotlib.pyplot as plt

    if max_points < 1:
        raise ValueError("max_points must be positive.")
    with path.open("rb") as stream:
        for line in stream:
            if line == b"end_header\n":
                break
        else:
            raise ValueError("Missing PLY header terminator.")
        offset = stream.tell()
    count, remainder = divmod(path.stat().st_size - offset, VERTEX.itemsize)
    if remainder or not count:
        raise ValueError(
            "Expected a nonempty binary XYZ/RGB cloud produced by this pipeline."
        )
    vertices = np.memmap(path, dtype=VERTEX, mode="r", offset=offset)
    sample = vertices[:: max(1, int(np.ceil(count / max_points)))]
    xyz = sample["xyz"]
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    ax.scatter(*xyz.T, c=sample["rgb"] / 255, s=1)
    ax.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)")
    ax.set_box_aspect(np.maximum(np.ptp(xyz, axis=0), 1))
    plt.show()
