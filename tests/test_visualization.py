"""Check the displayed scales and the geometry and colours of saved results."""

import json
import struct
from unittest.mock import Mock

import matplotlib
import numpy as np
import pytest
from PIL import Image

from stereo.geometry.depth import disparity_to_depth
from stereo.matching.ssd import stereo_ssd
from stereo.visualization.export import save_json, save_reconstruction, write_ply
from stereo.visualization.plot import plot_comparison, save_map
from stereo.visualization.viewer import show_cloud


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


@pytest.mark.parametrize(
    "quantity, index, limits, label, palette",
    [
        ("disparity", 0, (1, 8), "Disparity (px)", "magma"),
        ("depth", 1, (125, 1000), "Depth (mm)", "viridis"),
    ],
)
def test_comparison_and_single_panels_share_a_right_scale(
    tmp_path, samples, monkeypatch, quantity, index, limits, label, palette
):
    source = tmp_path / "values.npy"
    np.save(source, samples[index])
    methods = ("ssd", "sgm", "graphcut")
    figures = {}
    monkeypatch.setattr(
        "stereo.visualization.plot._save_figure",
        lambda fig, path: figures.update({path.stem: fig}),
    )
    plot_comparison(
        tmp_path / "comparison.png", dict.fromkeys(methods, source), limits, quantity
    )
    assert set(figures) == {"comparison", *(f"{m}_{quantity}" for m in methods)}
    for name, fig in figures.items():
        *panels, scale = fig.axes
        assert len(panels) == (3 if name == "comparison" else 1)
        assert scale.get_ylabel() == label
        assert scale.get_ylim() == limits
        assert scale.get_position().x0 > panels[-1].get_position().x1
        assert not fig.legends
        for ax in panels:
            (artist,) = ax.images
            assert artist.get_clim() == limits
            assert artist.get_cmap().name == palette
            assert ax.get_position().width * fig.get_figwidth() == pytest.approx(6)
            np.testing.assert_array_equal(
                np.ma.getmaskarray(artist.get_array()), np.isnan(samples[index])
            )


def test_single_candidate_does_not_invent_a_colour_range(tmp_path, samples):
    values = samples[0].copy()
    values[values != 2] = np.nan
    assert np.isfinite(values).any()
    np.save(tmp_path / "ssd.npy", values)
    save_map(tmp_path / "map.png", values, (2, 2), "disparity")
    assert (np.asarray(Image.open(tmp_path / "map.png"))[np.isnan(values)] == 221).all()
    plot_comparison(
        tmp_path / "plot.png", {"ssd": tmp_path / "ssd.npy"}, (2, 2), "disparity"
    )
    with Image.open(tmp_path / "plot.png") as image:
        assert image.width >= 1800
    assert (tmp_path / "plot.pdf").read_bytes().startswith(b"%PDF-")


def test_saved_grids_and_binary_vertices_correspond(tmp_path, samples, real_rgb):
    folder = tmp_path / "ssd"
    rgb = real_rgb[501:580, 702:790]
    K = np.array([[100, 0, 40], [0, 120, 35], [0, 0, 1]])
    ranges = {"disparity": (1, 8), "depth": (125, 1000)}
    save_reconstruction(folder, *samples, rgb, K, ranges)
    for quantity, expected in zip(ranges, samples, strict=True):
        saved = np.load(folder / f"{quantity}.npy", allow_pickle=False)
        assert saved.dtype == expected.dtype
        np.testing.assert_array_equal(saved, expected)
        with Image.open(folder / f"{quantity}.png") as image:
            assert image.size == expected.shape[::-1]

    depth = samples[1]
    v, u = np.nonzero(np.isfinite(depth))
    assert v.max() >= 64
    header, _, body = (
        (folder / "pointcloud.ply").read_bytes().partition(b"end_header\n")
    )
    assert b"format binary_little_endian 1.0" in header
    assert f"element vertex {len(v)}\n".encode() in header
    vertices = np.array(list(struct.iter_unpack("<fffBBB", body)))
    z = depth[v, u]
    expected_xyz = np.column_stack(((u - 40) * z / 100, (v - 35) * z / 120, z))
    np.testing.assert_array_equal(vertices[:, :3], expected_xyz.astype(np.float32))
    np.testing.assert_array_equal(vertices[:, 3:], rgb[v, u])


def test_mismatched_valid_pixels_are_rejected_before_saving(
    tmp_path, samples, real_rgb
):
    disparity, depth = samples
    folder = tmp_path / "ssd"
    with pytest.raises(ValueError, match="mask"):
        save_reconstruction(
            folder,
            disparity,
            np.nan_to_num(depth),
            real_rgb[501:580, 702:790],
            np.eye(3),
            {},
        )
    assert not folder.exists()


def test_json_preserves_numpy_values_and_rejects_nonfinite_numbers(tmp_path):
    path = tmp_path / "experiment.json"
    save_json(path, {"誤差": np.array([1.25, 2.5]), "count": np.int64(2)})
    expected = {"誤差": [1.25, 2.5], "count": 2}
    assert json.loads(path.read_text()) == expected
    for value in (np.nan, np.inf):
        with pytest.raises(ValueError):
            save_json(path, {"invalid": np.array([value])})
        assert json.loads(path.read_text()) == expected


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
