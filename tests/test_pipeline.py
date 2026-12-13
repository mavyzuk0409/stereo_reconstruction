"""Check search bounds, method-specific data terms and experiment integrity."""

import hashlib
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from stereo import config, pipeline
from stereo.config import Settings
from stereo.experiment import record_inputs


def test_scene_limits_use_the_depth_interval_and_board_limits_use_observations():
    # f_x b = 1000 px mm. The scene keeps integer d from ceil(1000/300)
    # through floor(1000/90), even though the board occupies a smaller interval.
    observed = np.array([6.1, 7.8])
    scene = pipeline._search_ranges(1000, 20, observed, (90, 300))
    assert scene == {"disparity": (4, 11), "depth": (1000 / 11, 250)}
    board = pipeline._search_ranges(1000, 20, observed, None)
    assert board == {"disparity": (4, 10), "depth": (100, 250)}
    clipped = pipeline._search_ranges(1000, 10, np.array([1.9, 8.4]), None)
    assert clipped["disparity"] == (1, 9)


@pytest.mark.parametrize(
    "methods, volumes", [(("ssd",), 0), (("graphcut",), 1), (("sgm", "graphcut"), 2)]
)
def test_volume_space_counts_simultaneous_int32_maps(
    tmp_path, monkeypatch, methods, volumes
):
    # 100 pixels, 4 candidate labels (both endpoints included).
    required = volumes * 100 * 4 * 4
    disk = SimpleNamespace(free=required)
    monkeypatch.setattr(pipeline.shutil, "disk_usage", lambda path: disk)
    pipeline._check_volume_space(tmp_path, methods, 100, (3, 6))
    if volumes:
        disk.free -= 1
        with pytest.raises(OSError, match="Insufficient"):
            pipeline._check_volume_space(tmp_path, methods, 100, (3, 6))


@pytest.mark.parametrize("method", ["sgm", "graphcut"])
def test_directional_costs_use_the_intended_window_and_both_views(
    tmp_path, monkeypatch, real_gray, method
):
    patch = np.rint(real_gray[501:523, 700:740]).astype(np.uint8)
    # At d = u_left - u_right = 2, left[:, 2:] equals right[:, :-2].
    gray = (patch[:, :-2], patch[:, 2:])
    masks = tuple(np.isfinite(image) for image in gray)
    settings = Settings(methods=(method,), window=5)
    # Run the real cost and optimization code in process so we can verify the
    # valid window support independently of the spawned worker's memory usage.
    monkeypatch.setattr(pipeline, "_run_worker", lambda fn, *args: fn(*args))
    disparity, row, histories = pipeline._match_pair(
        method, tmp_path, gray, masks, (2, 2), settings
    )
    valid = np.isfinite(disparity)
    expected = np.zeros_like(valid)
    if method == "sgm":
        expected[2:-2, 4:-2] = True
        assert histories == {}
    else:
        expected[:, 2:] = True
        assert set(histories) == {"left", "right"}
        assert all(history[-1] == 0 for history in histories.values())
    np.testing.assert_array_equal(valid, expected)
    assert (disparity[valid] == 2).all()
    assert row["valid_pixels"] == expected.sum()


def test_references_must_be_named_and_share_the_left_grid(tmp_path, real_gray):
    path = tmp_path / "depth.npy"
    np.save(path, real_gray[:3, :4])
    with pytest.raises(ValueError, match="grid"):
        pipeline._load_references({"depth": path}, (4, 3))
    with pytest.raises(ValueError, match="keys"):
        pipeline.run_reconstruction(tmp_path / "run", reference_paths={"z": path})


def test_existing_results_are_preserved_and_failed_runs_are_not_published(
    tmp_path, monkeypatch
):
    existing = tmp_path / "previous"
    existing.mkdir()
    result = existing / "experiment.json"
    result.write_text("{}")

    def fail_after_writing(output, settings, references):
        (output / "incomplete").touch()
        raise RuntimeError("evaluation failed")

    monkeypatch.setattr(pipeline, "_compute", fail_after_writing)
    with pytest.raises(FileExistsError):
        pipeline.run_reconstruction(existing)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        pipeline.run_reconstruction(tmp_path / "next")
    assert list(tmp_path.iterdir()) == [existing]
    assert result.read_text() == "{}"


def test_source_archive_and_hashes_cover_actual_inputs(tmp_path, real_gray):
    reference = tmp_path / "reference.npy"
    np.save(reference, real_gray[:3, :4])
    record = record_inputs(tmp_path, {"disparity": reference})
    source = tmp_path / "source.zip"
    with ZipFile(source) as archive:
        for name in (
            "main.py",
            "src/stereo/pipeline.py",
            "src/stereo/experiment.py",
            "uv.lock",
        ):
            assert archive.read(name) == (config.ROOT / name).read_bytes()
        assert not any(name.startswith("data/") for name in archive.namelist())
    assert record["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert (
        record["reference_sha256"]["disparity"]
        == hashlib.sha256(reference.read_bytes()).hexdigest()
    )
    for path in (config.LEFT_IMAGE, config.RIGHT_IMAGE):
        name = str(path.relative_to(config.ROOT))
        assert (
            record["image_sha256"][name]
            == hashlib.sha256(path.read_bytes()).hexdigest()
        )
