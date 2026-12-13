"""Inspect a reconstruction in Open3D with the rectified camera axes."""

from math import radians, tan
from pathlib import Path

import numpy as np


def show_cloud(path: Path) -> None:
    """Display all XYZ/RGB vertices in the rectified left-camera frame.

    Parameters
    ----------
    path : Path
        Colour PLY exported by the pipeline. Coordinates are in mm.

    Raises
    ------
    FileNotFoundError
        If the requested file does not exist.
    ValueError
        If the cloud lacks RGB data or has no finite spatial extent.
    """
    if not path.is_file():
        raise FileNotFoundError(path)

    # Load the GUI and its dependencies only for an explicit viewer request.
    import open3d as o3d

    cloud = o3d.io.read_point_cloud(str(path))
    if not cloud.has_points() or not cloud.has_colors():
        raise ValueError(f"Expected a nonempty point cloud with RGB colours: {path}")

    if not np.isfinite(np.asarray(cloud.points)).all():
        raise ValueError(f"Nonfinite point coordinates in {path}.")
    extent = cloud.get_axis_aligned_bounding_box().get_max_extent()
    if extent == 0:
        raise ValueError("The point cloud has no spatial extent.")

    # Open3D 0.19 uses a 60-degree vertical field of view. Choose the
    # orbit centre so eye = lookat + distance * front is the left origin.
    zoom = 0.1
    vertical_fov = radians(60)
    distance = zoom * extent / tan(vertical_fov / 2)
    o3d.visualization.draw_geometries(
        [cloud],
        window_name=f"{path.parent.name} | Rectified left camera (mm) | {len(cloud.points):,} points",
        width=1200,
        height=900,
        front=[0, 0, -1],
        up=[0, -1, 0],
        lookat=[0, 0, distance],
        zoom=zoom,
    )
