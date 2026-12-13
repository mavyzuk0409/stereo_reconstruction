"""Diagnostic figures; numerical maps remain available separately as NPY files."""

from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image


def save_map(path: Path, values: np.ndarray, limits: tuple) -> None:
    """Use one shared colour scale per quantity, with invalid samples in black."""
    palette = matplotlib.colormaps["viridis"](np.linspace(0, 1, 256), bytes=True)[:, :3]
    low, high = limits
    rgb = np.empty((*values.shape, 3), np.uint8)
    for top in range(0, len(values), 64):
        rows = values[top : top + 64]
        valid = np.isfinite(rows)
        fraction = (np.where(valid, rows, low) - low) / max(high - low, 1e-12)
        colors = palette[np.rint(255 * np.clip(fraction, 0, 1)).astype(np.uint8)]
        colors[~valid] = 0
        rgb[top : top + len(rows)] = colors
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


def plot_comparison(path: Path, maps: dict, limits: tuple, unit: str) -> None:
    """Render a labelled comparison figure with a single physical colour scale."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(5 * len(maps), 4), layout="constrained")
    axes = fig.subplots(1, len(maps), squeeze=False)[0]
    for ax, (name, map_path) in zip(axes, maps.items(), strict=True):
        values = np.load(map_path, mmap_mode="r")
        # Subsample only the overview figure; saved method maps retain every pixel.
        step = max(1, values.shape[1] // 800)
        cmap = matplotlib.colormaps["viridis"].with_extremes(bad="black")
        artist = ax.imshow(
            values[::step, ::step], vmin=limits[0], vmax=limits[1], cmap=cmap
        )
        ax.set_title(name.upper())
        ax.set_axis_off()
    fig.colorbar(artist, ax=list(axes), label=unit)
    fig.savefig(path)
