"""Check scene search controls, physical colour scales and Open3D input."""

import sys
from unittest.mock import Mock

import matplotlib
import numpy as np
import pytest
from PIL import Image

import main
from stereo.geometry.depth import disparity_to_depth
from stereo.matching.ssd import stereo_ssd
from stereo.visualization.export import write_ply
from stereo.visualization.plot import plot_comparison, save_map
from stereo.visualization.viewer import show_cloud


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


@pytest.fixture(scope="module")
def samples(real_gray):
    """Use a real luminance patch across two strips with invalid window edges."""
    patch = np.rint(real_gray[501:580, 700:790]).astype(np.uint8)
    valid = np.ones_like(patch, dtype=bool)
    disparity, _ = stereo_ssd(
        patch[:, 2:], patch[:, :-2], valid[:, 2:], valid[:, :-2], (1, 8), 5
    )
    return disparity, disparity_to_depth(disparity, 100, 10)


@pytest.mark.parametrize(
    "quantity, index, limits, palette, background",
    [
        ("disparity", 0, (1, 8), "magma", 221),
        ("depth", 1, (125, 1000), "viridis", 255),
    ],
)
def test_saved_scale_and_invalid_background(
    tmp_path, samples, quantity, index, limits, palette, background
):
    values = samples[index]
    before = values.copy()
    path = tmp_path / "map.png"
    save_map(path, values, limits, quantity)
    rgb = np.asarray(Image.open(path))
    valid = np.isfinite(values)
    assert valid.any() and not valid.all()
    assert rgb.shape == (*values.shape, 3)
    assert (rgb[~valid] == background).all()
    fraction = (values[valid] - limits[0]) / (limits[1] - limits[0])
    expected = matplotlib.colormaps[palette](fraction, bytes=True)[:, :3]
    np.testing.assert_array_equal(rgb[valid], expected)
    np.testing.assert_array_equal(values, before)


def test_comparison_uses_one_physical_scale(tmp_path, samples, monkeypatch):
    from matplotlib.figure import Figure

    path = tmp_path / "ssd.npy"
    np.save(path, samples[0])
    figures = []
    monkeypatch.setattr(
        Figure, "savefig", lambda fig, *args, **kwargs: figures.append(fig)
    )
    plot_comparison(
        tmp_path / "plot.png", {"ssd": path, "sgm": path}, (1, 8), "disparity"
    )
    first, second, scale = figures[0].axes
    assert scale.get_ylabel() == "Disparity (px)"
    for ax in (first, second):
        (artist,) = ax.images
        assert artist.get_clim() == (1, 8)
        assert artist.get_cmap().name == "magma"
        np.testing.assert_allclose(artist.get_cmap().get_bad()[:3], 221 / 255)


def test_open3d_preserves_every_vertex_and_its_colour(
    tmp_path, samples, real_rgb, monkeypatch
):
    import open3d as o3d

    depth = samples[1]
    rgb = real_rgb[501:580, 702:790]
    K = np.array([[100, 0, 40], [0, 120, 35], [0, 0, 1]])
    path = tmp_path / "cloud.ply"
    write_ply(path, depth, rgb, K)
    displayed = Mock()
    monkeypatch.setattr(o3d.visualization, "draw_geometries", displayed)
    show_cloud(path)
    (cloud,) = displayed.call_args.args[0]
    view = displayed.call_args.kwargs
    extent = cloud.get_axis_aligned_bounding_box().get_max_extent()
    distance = view["zoom"] * extent / np.tan(np.deg2rad(30))
    eye = view["lookat"] + distance * np.asarray(view["front"])
    np.testing.assert_allclose(eye, np.zeros(3), atol=1e-10)
    assert view["up"] == [0, -1, 0]
    xyz = np.asarray(cloud.points)
    v, u = np.nonzero(np.isfinite(depth))
    np.testing.assert_array_equal(xyz[:, 2], depth[v, u])
    np.testing.assert_allclose(np.asarray(cloud.colors), rgb[v, u] / 255)
    pixels = xyz @ K.T
    np.testing.assert_allclose(
        pixels[:, :2] / pixels[:, 2:], np.column_stack((u, v)), rtol=0, atol=1e-5
    )
