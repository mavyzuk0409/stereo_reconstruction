"""Display stereo measurements with one physical scale per quantity."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from PIL import Image

# The PNGs and the panels use the same palettes and invalid-sample colours.
SCALES = {
    "disparity": (
        "Disparity (px)",
        mpl.colormaps["magma"].with_extremes(bad="#dddddd"),
    ),
    "depth": ("Depth (mm)", mpl.colormaps["viridis"].with_extremes(bad="white")),
}
PANEL_WIDTH = 6.0  # inches per method, also in side-by-side comparisons
FIGURE_DPI = 300
METHOD_NAMES = {"ssd": "SSD", "sgm": "SGM", "graphcut": "Graph cut"}


def _save_figure(fig: Figure, path: Path) -> None:
    """Keep text as embedded fonts and omit the variable PDF creation date."""
    with mpl.rc_context({"pdf.fonttype": 42}):
        fig.savefig(path, dpi=FIGURE_DPI)
        fig.savefig(
            path.with_suffix(".pdf"), dpi=FIGURE_DPI, metadata={"CreationDate": None}
        )


def save_map(
    path: Path, values: np.ndarray, limits: tuple[float, float], quantity: str
) -> None:
    """Write a full-resolution RGB map without axes or annotations.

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
    _, cmap = SCALES[quantity]
    norm = mpl.colors.Normalize(*limits, clip=True)
    rgb = np.empty((*values.shape, 3), np.uint8)
    for top in range(0, len(values), 64):
        strip = np.ma.masked_invalid(values[top : top + 64])
        rgb[top : top + len(strip)] = cmap(norm(strip), bytes=True)[..., :3]
    Image.fromarray(rgb).save(path, compress_level=1)


def plot_reprojection(path: Path, names: list[str], errors: np.ndarray) -> None:
    """Plot the per-view reprojection RMSE in calibration order.

    Parameters
    ----------
    path : Path
        Output PNG. A PDF is saved alongside it.
    names, errors : list of str, ndarray of shape (N,)
        Accepted calibration filenames and their corresponding RMSE in pixels.
    """
    fig = Figure(figsize=(7.1, 3.1), layout="constrained")
    ax = fig.subplots()
    positions = np.arange(len(names))
    ax.bar(positions, errors, width=0.72, color="#24577a")
    ax.set_xticks(positions, names, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Reprojection RMSE (px)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce1e5", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.015)
    _save_figure(fig, path)


def _map_figure(maps, limits, quantity):
    """Allocate six inches per panel and a separate right-hand colour scale."""
    label, cmap = SCALES[quantity]
    norm = mpl.colors.Normalize(*limits, clip=True)
    count = len(maps)
    rows, columns = next(iter(maps.values())).shape
    panel_height = PANEL_WIDTH * rows / columns
    gap = 0.15
    # Allow for reduction to a single column or a full-width comparison.
    font_size = 18 if count == 1 else 24
    width = count * (PANEL_WIDTH + gap) + 2.2
    height = panel_height + 0.85
    fig = Figure(figsize=(width, height))

    # Fixed dimensions keep the maps equally large for one or three methods.
    for i, (name, values) in enumerate(maps.items()):
        left = gap + i * (PANEL_WIDTH + gap)
        ax = fig.add_axes(
            [left / width, 0.25 / height, PANEL_WIDTH / width, panel_height / height]
        )
        ax.imshow(values, norm=norm, cmap=cmap, interpolation="nearest")
        title = METHOD_NAMES[name]
        ax.set_title(
            f"({chr(97 + i)}) {title}" if count > 1 else title,
            fontsize=font_size + 2,
            pad=9,
        )
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_linewidth(0.6)
            spine.set_color("#606870")

    low, high = limits
    if low == high:
        # A colour bar would invent a range around the only admissible value.
        fig.text(
            1 - 1.05 / width,
            0.5,
            f"{label}\n{low:g}",
            ha="center",
            va="center",
            fontsize=font_size - 4,
        )
    else:
        scale = fig.add_axes(
            [1 - 1.97 / width, 0.25 / height, 0.20 / width, panel_height / height]
        )
        bar = fig.colorbar(
            mpl.cm.ScalarMappable(norm, cmap), cax=scale, orientation="vertical"
        )
        bar.locator = mpl.ticker.MaxNLocator(nbins=6, integer=quantity == "disparity")
        bar.formatter = mpl.ticker.ScalarFormatter(useOffset=False)
        bar.update_ticks()
        bar.set_label(label, fontsize=font_size)
        bar.outline.set_linewidth(0.6)
        scale.tick_params(labelsize=font_size, length=3)
    return fig


def plot_comparison(
    path: Path, maps: dict[str, Path], limits: tuple[float, float], quantity: str
) -> None:
    """Render a comparison and individual labelled panels at the same scale.

    Parameters
    ----------
    path : Path
        Comparison PNG. Each figure also has a PDF with embedded labels.
    maps : dict
        Method name to numerical NPY map on the rectified left grid.
    limits : tuple[float, float]
        Inclusive limits shared by all panels, in px or mm.
    quantity : str
        Either "disparity" or "depth".
    """
    panels = {}
    for name, map_path in maps.items():
        values = np.load(map_path, mmap_mode="r", allow_pickle=False)
        # Only the figure is sampled. The saved maps keep the original grid.
        step = max(1, int(values.shape[1] / (PANEL_WIDTH * FIGURE_DPI)))
        panels[name] = values[::step, ::step]
    _save_figure(_map_figure(panels, limits, quantity), path)
    if len(panels) > 1:
        for name, values in panels.items():
            single = _map_figure({name: values}, limits, quantity)
            _save_figure(single, path.with_name(f"{name}_{quantity}.png"))
