"""Check the stereo search range and method selection."""

import sys

import pytest

import main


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
    captured = []
    monkeypatch.setattr(sys, "argv", ["main.py", *options])
    monkeypatch.setattr(
        main,
        "run_reconstruction",
        lambda path, settings, refs: captured.append(settings),
    )
    main.main()
    (settings,) = captured
    assert settings.methods == methods
    assert settings.depth_mm == depths


def test_board_and_scene_limits_are_mutually_exclusive(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["main.py", "--board-only", "--depth-mm", "750", "10000"]
    )
    with pytest.raises(SystemExit) as error:
        main.main()
    assert error.value.code == 2
