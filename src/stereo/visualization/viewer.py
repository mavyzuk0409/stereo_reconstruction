"""Inspect a reconstruction in Open3D with the rectified camera axes."""

from math import radians, tan
from pathlib import Path


def show_cloud(path: Path) -> None:
    """Display all XYZ/RGB vertices in the original left-camera frame.

    Parameters
    ----------
    path : Path
        Colour PLY exported by the pipeline. Coordinates are in mm.

    Raises
    ------
    FileNotFoundError
        If the requested file does not exist.
    ValueError
        If the cloud is empty or lacks vertex colours.
    """
    if not path.is_file():
        raise FileNotFoundError(path)

    # Load the GUI and its dependencies only for an explicit viewer request.
    import open3d as o3d

    cloud = o3d.io.read_point_cloud(str(path))
    if not cloud.has_points() or not cloud.has_colors():
        raise ValueError(f"Expected a nonempty point cloud with RGB colours: {path}")

    # Open3D 0.19 ViewControl places the eye at lookat + distance * front.
    # Its vertical field of view is 60 degrees. Place the eye at the
    # rectified left optical centre, with +Z forward and +Y down.
    zoom = 0.1
    extent = cloud.get_axis_aligned_bounding_box().get_max_extent()
    distance = zoom * extent / tan(radians(30))
    o3d.visualization.draw_geometries(
        [cloud],
        window_name=f"Stereo reconstruction (mm) - {path.parent.name}",
        width=1200,
        height=900,
        front=[0, 0, -1],
        up=[0, -1, 0],
        lookat=[0, 0, distance],
        zoom=zoom,
    )
