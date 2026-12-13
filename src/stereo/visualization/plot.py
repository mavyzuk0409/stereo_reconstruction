"""Diagnostic figures; numerical maps remain available separately as NPY files."""

from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

# Invalid samples have a separate colour and never enter the physical scale.
COLORMAPS = {
    "disparity": matplotlib.colormaps["magma"].with_extremes(bad="#dddddd"),
    "depth": matplotlib.colormaps["viridis"].with_extremes(bad="white"),
}


def save_map(
    path: Path, values: np.ndarray, limits: tuple[float, float], quantity: str
) -> None:
    """Write an RGB map at the original resolution using the comparison scale.

    Parameters
    ----------
    path : Path
        Output PNG path.
    values : ndarray, shape (H, W)
        Left disparity in px or axial depth in mm. Nonfinite samples are invalid.
    limits : tuple[float, float]
        Inclusive physical limits common to all methods.
    quantity : str
        Either "disparity" or "depth".
    """
    cmap = COLORMAPS[quantity]
    norm = matplotlib.colors.Normalize(*limits, clip=True)
    rgb = np.empty((*values.shape, 3), np.uint8)
    for top in range(0, len(values), 64):
        strip = np.ma.masked_invalid(values[top : top + 64])
        rgb[top : top + len(strip)] = cmap(norm(strip), bytes=True)[..., :3]
    Image.fromarray(rgb).save(path, compress_level=1)


def plot_reprojection(path: Path, names: list[str], errors: np.ndarray) -> None:
    """Plot per-view calibration errors in pixels."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 4), layout="constrained")
    ax = fig.subplots()
    ax.bar(names, errors)
    ax.tick_params(axis="x", labelrotation=70, labelsize=7)
    ax.set_ylabel("Reprojection RMSE (px)")
    fig.savefig(path)


def plot_comparison(
    path: Path, maps: dict[str, Path], limits: tuple[float, float], quantity: str
) -> None:
    """Render a labelled comparison figure with a single physical colour scale."""
    from matplotlib.figure import Figure

    cmap = COLORMAPS[quantity]
    label = {"disparity": "Disparity (px)", "depth": "Depth (mm)"}[quantity]
    fig = Figure(figsize=(6 * len(maps) + 1, 5), layout="constrained")
    axes = fig.subplots(1, len(maps), squeeze=False)[0]
    for ax, (name, map_path) in zip(axes, maps.items(), strict=True):
        values = np.load(map_path, mmap_mode="r")
        # Only the overview is subsampled. Nearest neighbours preserve the mask.
        step = max(1, values.shape[1] // 1000)
        artist = ax.imshow(
            values[::step, ::step],
            vmin=limits[0],
            vmax=limits[1],
            cmap=cmap,
            interpolation="nearest",
        )
        ax.set_title(name.upper())
        ax.set(xticks=[], yticks=[])
    if limits[0] == limits[1]:
        fig.suptitle(f"{label} = {limits[0]:g}")
    else:
        fig.colorbar(artist, ax=list(axes), label=label)
    fig.savefig(path, dpi=160)
