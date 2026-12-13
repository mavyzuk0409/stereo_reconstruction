"""Command-line entry point for stereo reconstruction."""

import argparse
from datetime import datetime
from pathlib import Path

from stereo.calibration.session import (
    collect_calibration_points as _collect_calibration_points,  # noqa: F401
)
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
    )
    parser.add_argument("--depth-mm", type=float, nargs=2, metavar=("NEAR", "FAR"))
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
    parser.add_argument("--view", type=Path, help="Display a previously exported PLY")
    args = parser.parse_args()
    if args.view:
        show_cloud(args.view)
        return
    output = args.output or OUTPUT_DIR / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    settings = Settings(
        tuple(args.methods),
        args.window,
        args.depth_mm,
        args.lr_tolerance_px,
        args.max_sweeps,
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
