"""Check the arguments delivered to reconstruction and to the Open3D viewer."""

from pathlib import Path
from unittest.mock import Mock

import pytest

import main
from stereo.config import OUTPUT_DIR, Settings


@pytest.mark.parametrize(
    "options, depths, methods",
    [
        ([], (750, 10000), ("ssd",)),
        (["--depth-mm", "900", "4500"], (900, 4500), ("ssd",)),
        (
            ["--board-only", "--methods", "ssd", "sgm", "graphcut"],
            None,
            ("ssd", "sgm", "graphcut"),
        ),
    ],
)
def test_scene_and_board_cli(monkeypatch, options, depths, methods):
    run = Mock()
    monkeypatch.setattr(main, "run_reconstruction", run)
    main.main(options)
    output, settings, references = run.call_args.args
    assert output.parent == OUTPUT_DIR
    assert settings == Settings(methods=methods, depth_mm=depths)
    assert references == {}


def test_explicit_options_reach_the_pipeline(monkeypatch):
    run = Mock()
    monkeypatch.setattr(main, "run_reconstruction", run)
    main.main(
        [
            "--output",
            "output/run",
            "--methods",
            "graphcut",
            "sgm",
            "--window",
            "7",
            "--lr-tolerance-px",
            "0.5",
            "--max-sweeps",
            "3",
            "--reference-depth",
            "z.npy",
            "--reference-disparity",
            "d.npy",
        ]
    )
    run.assert_called_once_with(
        Path("output/run"),
        Settings(
            methods=("graphcut", "sgm"), window=7, lr_tolerance_px=0.5, max_sweeps=3
        ),
        {"disparity": Path("d.npy"), "depth": Path("z.npy")},
    )


def test_view_only_opens_the_requested_cloud(monkeypatch):
    viewer = Mock()
    monkeypatch.setattr(main, "show_cloud", viewer)
    monkeypatch.setattr(main, "run_reconstruction", Mock(side_effect=AssertionError))
    main.main(["--view", "cloud.ply"])
    viewer.assert_called_once_with(Path("cloud.ply"))


@pytest.mark.parametrize(
    "options",
    [
        ["--board-only", "--depth-mm", "750", "10000"],
        ["--view", "cloud.ply", "--methods", "ssd"],
        ["--methods", "ssd", "ssd"],
        ["--depth-mm", "1000", "999"],
        ["--depth-mm", "750", "inf"],
        ["--lr-tolerance-px", "nan"],
        ["--lr-tolerance-px", "-1"],
        ["--window", "4"],
        ["--methods", "sgm", "--window", "65"],
        ["--methods", "graphcut", "--max-sweeps", "0"],
    ],
)
def test_invalid_options_stop_before_processing(monkeypatch, options):
    monkeypatch.setattr(main, "run_reconstruction", Mock(side_effect=AssertionError))
    monkeypatch.setattr(main, "show_cloud", Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit) as error:
        main.main(options)
    assert error.value.code == 2
