"""Reconstruct a calibrated stereo pair or view a saved point cloud."""

import argparse
from datetime import datetime
from pathlib import Path

from stereo.config import BOARD_MARGIN_PX, METHODS, OUTPUT_DIR, Settings
from stereo.pipeline import run_reconstruction
from stereo.visualization.viewer import show_cloud


def _parser() -> argparse.ArgumentParser:
    # Leave omitted parameters to Settings. This also distinguishes explicit
    # reconstruction options from defaults when opening an existing cloud.
    parser = argparse.ArgumentParser(
        description=__doc__, argument_default=argparse.SUPPRESS
    )
    parser.add_argument("--view", type=Path, help="View a PLY in Open3D (use alone).")
    parser.add_argument("--output", type=Path, help="New experiment directory.")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        help="Methods in comparison order (default: SSD only).",
    )
    search = parser.add_mutually_exclusive_group()
    search.add_argument(
        "--depth-mm",
        type=float,
        nargs=2,
        metavar=("NEAR", "FAR"),
        help=f"Scene depth bounds in mm (default: {Settings.depth_mm}).",
    )
    search.add_argument(
        "--board-only",
        dest="depth_mm",
        action="store_const",
        const=None,
        help=f"Use observed board disparities with a {BOARD_MARGIN_PX} px margin.",
    )
    parser.add_argument(
        "--window",
        type=int,
        help=f"Odd SSD/SGM width in px (default: {Settings.window}).",
    )
    parser.add_argument(
        "--lr-tolerance-px",
        type=float,
        help=f"Left-right tolerance in px (default: {Settings.lr_tolerance_px}).",
    )
    parser.add_argument(
        "--max-sweeps",
        type=int,
        help=f"Graph-cut sweep limit (default: {Settings.max_sweeps}).",
    )
    parser.add_argument(
        "--reference-disparity", type=Path, help="Rectified left disparity NPY (px)."
    )
    parser.add_argument(
        "--reference-depth", type=Path, help="Rectified left depth NPY (mm)."
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run one experiment or inspect a saved point cloud.

    Parameters
    ----------
    argv : list of str, optional
        Arguments without the script name. Defaults to the command line.
    """
    parser = _parser()
    options = vars(parser.parse_args(argv))
    if "view" in options:
        if len(options) != 1:
            parser.error("--view cannot be combined with reconstruction options.")
        show_cloud(options["view"])
        return

    output = options.pop("output", None) or OUTPUT_DIR / datetime.now().strftime(
        "%Y%m%d-%H%M%S-%f"
    )
    references = {}
    for quantity in ("disparity", "depth"):
        path = options.pop(f"reference_{quantity}", None)
        if path is not None:
            references[quantity] = path
    if "methods" in options:
        options["methods"] = tuple(options["methods"])
    if options.get("depth_mm") is not None:
        options["depth_mm"] = tuple(options["depth_mm"])
    try:
        settings = Settings(**options)
    except ValueError as error:
        parser.error(str(error))
    run_reconstruction(output, settings, references)


if __name__ == "__main__":
    main()
