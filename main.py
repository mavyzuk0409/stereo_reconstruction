"""Command-line entry point for stereo reconstruction."""

import argparse
from datetime import datetime
from pathlib import Path

from stereo.config import OUTPUT_DIR
from stereo.pipeline import Settings, run_reconstruction
from stereo.visualization.viewer import show_cloud


def main() -> None:
    """Run the requested methods on the original-resolution image pair."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New experiment directory")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("ssd", "sgm", "graphcut"),
        default=Settings.methods,
        help="Default: SSD only. Explicitly select methods for a comparison.",
    )
    search = parser.add_mutually_exclusive_group()
    search.add_argument(
        "--depth-mm",
        type=float,
        nargs=2,
        metavar=("NEAR", "FAR"),
        default=Settings.depth_mm,
        help="Scene depths in mm (default: %(default)s).",
    )
    search.add_argument(
        "--board-only",
        action="store_true",
        help="Search observed board disparities with a 2 px margin.",
    )
    parser.add_argument("--window", type=int, default=Settings.window)
    parser.add_argument(
        "--lr-tolerance-px", type=float, default=Settings.lr_tolerance_px
    )
    parser.add_argument("--max-sweeps", type=int, default=Settings.max_sweeps)
    parser.add_argument(
        "--reference-disparity", type=Path, help="Rectified left disparity NPY (px)"
    )
    parser.add_argument(
        "--reference-depth", type=Path, help="Rectified left depth NPY (mm)"
    )
    parser.add_argument(
        "--view", type=Path, help="Inspect an RGB point cloud in Open3D"
    )
    args = parser.parse_args()
    if args.view:
        show_cloud(args.view)
        return
    output = args.output or OUTPUT_DIR / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    settings = Settings(
        methods=tuple(args.methods),
        window=args.window,
        depth_mm=None if args.board_only else tuple(args.depth_mm),
        lr_tolerance_px=args.lr_tolerance_px,
        max_sweeps=args.max_sweeps,
    )
    references = {
        k: v
        for k, v in (
            ("depth", args.reference_depth),
            ("disparity", args.reference_disparity),
        )
        if v is not None
    }
    run_reconstruction(output, settings, references)


if __name__ == "__main__":
    main()
