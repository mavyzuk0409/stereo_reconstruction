"""Check denominators, units and the distinction between missing and bad matches."""

import csv
import json

import numpy as np
import pytest

from stereo.evaluation.comparison import compare_board_corners, compare_methods
from stereo.evaluation.metrics import error_metrics


def test_metrics_use_paired_finite_samples_and_a_strict_limit():
    estimate = np.array([5, 3, 7, 9, np.nan, np.inf])
    reference = np.array([4, 6, 7, -np.inf, 1, 0])
    result = error_metrics(estimate, reference, 1)
    assert result["count"] == 3
    assert result["mae"] == pytest.approx(4 / 3)
    assert result["rmse"] == pytest.approx(np.sqrt(10 / 3))
    assert result["bad_fraction"] == pytest.approx(1 / 3)


def test_subtraction_precedes_absolute_error_in_signed_precision():
    estimated = np.array([0, 255], np.uint8)
    observed = np.array([255, 1], np.uint8)
    result = error_metrics(estimated, observed, mask=np.array([True, False]))
    assert result == {"count": 1, "mae": 255, "rmse": 255}


def test_empty_intersection_is_unevaluated():
    a = np.array([np.nan, 1])
    with np.errstate(all="raise"):
        result = error_metrics(a, a[::-1], 0)
    assert result == {"count": 0, "mae": None, "rmse": None, "bad_fraction": None}


@pytest.mark.parametrize("threshold", [-1, np.inf, np.nan])
def test_invalid_bad_pixel_threshold(threshold):
    values = np.array([1])
    with pytest.raises(ValueError, match="threshold"):
        error_metrics(values, values, threshold)


def test_no_broadcasting_or_integer_indexing_of_evaluation_masks():
    values = np.array([2, 3])
    with pytest.raises(ValueError, match="shape"):
        error_metrics(values, values[:, None])
    for mask in (np.array([True]), np.array([0, 1])):
        with pytest.raises(ValueError, match="mask"):
            error_metrics(values, values, mask=mask)


def _write_samples(root, method, disparity):
    """Tabulate a single scanline of numeric samples with f_x b = 12 px mm."""
    folder = root / method
    folder.mkdir()
    d = np.asarray([disparity], dtype=float)
    np.save(folder / "disparity.npy", d)
    np.save(folder / "depth.npy", 12 / d)


def _read_rows(path):
    with path.open() as stream:
        return {row["method"]: row for row in csv.DictReader(stream)}


def test_dense_errors_use_common_pixels_and_quantity_specific_references(
    tmp_path, monkeypatch
):
    # Both methods return three values, but only two locations coincide.
    _write_samples(tmp_path, "ssd", [2, 3, np.nan, 4])
    _write_samples(tmp_path, "sgm", [np.nan, 5, 1, 4])
    rows = [{"method": "ssd"}, {"method": "sgm"}]
    reference = np.array([[2, 3, 2, np.nan]])
    monkeypatch.setattr(
        "stereo.evaluation.comparison.plot_comparison", lambda *args: None
    )
    compare_methods(
        tmp_path,
        rows,
        {"disparity": (1, 5), "depth": (2, 12)},
        {"disparity": reference},
    )

    result = _read_rows(tmp_path / "comparison/metrics.csv")
    for row in result.values():
        assert int(row["common_valid_pixels"]) == 2
        assert float(row["common_valid_fraction"]) == 0.5
        assert int(row["disparity_reference_count"]) == 2
        assert int(row["common_disparity_reference_count"]) == 1
        assert row["depth_rmse_mm"] == row["common_depth_mae_mm"] == ""
    assert float(result["ssd"]["common_disparity_rmse_px"]) == 0
    assert float(result["sgm"]["disparity_bad_fraction_gt_1px"]) == 0.5
    assert float(result["sgm"]["common_disparity_bad_fraction_gt_1px"]) == 1
    assert float(result["sgm"]["common_disparity_rmse_px"]) == 2


@pytest.fixture
def board(tmp_path):
    # Opposite rotations cancel, but the rectifying turn also maps the
    # translation (-3, 0, 0) to (0, 0, 3). The board is at Z_rect = 3 mm.
    rect = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    left = np.array([[3.25, 0], [5.25, 0], [6.75, 0], [-1, 0], [7.75, 0]])
    right = left.copy()
    right[:, 0] -= [2, 4, 3, 1, 2]
    calibration = {
        "rectified_K": [[6, 0, 3], [0, 6, 0], [0, 0, 1]],
        "baseline_mm": 2,
        "rotation_world_to_camera": [rect.T.tolist()],
        "translation_world_to_camera_mm": [[-3, 0, 0]],
        "rectifying_rotations": [rect.tolist()],
        "rectified_corners_px": [left.tolist(), right.tolist()],
    }
    (tmp_path / "calibration").mkdir()
    (tmp_path / "comparison").mkdir()
    (tmp_path / "calibration/extrinsic.json").write_text(json.dumps(calibration))
    return tmp_path


def test_board_errors_use_the_same_corner_indices_and_known_plane(board):
    # The final two observations round outside the grid. Column -1 must
    # never wrap to the valid sample in column 7.
    _write_samples(board, "ssd", [1, 1, 1, 2, 1, 3, 1, np.nan])
    _write_samples(board, "sgm", [1, 1, 1, np.nan, 1, 4, 1, 1])
    compare_board_corners(board, ("ssd", "sgm"))
    rows = _read_rows(board / "comparison/board_correspondences.csv")
    for row in rows.values():
        assert int(row["observed_corners"]) == 5
        assert int(row["valid_corners"]) == 2
        assert int(row["common_valid_corners"]) == 1
    # SSD depths 6 and 4 vs observed 6 and 3. Plane offsets are 3 and 1.
    assert float(rows["ssd"]["depth_from_disparity_rmse_mm"]) == pytest.approx(
        np.sqrt(0.5)
    )
    assert float(rows["ssd"]["plane_rmse_mm"]) == pytest.approx(np.sqrt(5))
    assert float(rows["ssd"]["common_rmse_px"]) == 1
    assert float(rows["ssd"]["common_bad_fraction_gt_1px"]) == 0
    assert float(rows["sgm"]["common_plane_rmse_mm"]) == 0
    assert float(rows["sgm"]["bad_fraction_gt_1px"]) == 0.5


def test_empty_common_board_set_preserves_each_methods_own_error(board):
    _write_samples(board, "ssd", [1, 1, 1, 2, 1, np.nan, 1, np.nan])
    _write_samples(board, "sgm", [1, 1, 1, np.nan, 1, 3, 1, np.nan])
    with np.errstate(all="raise"):
        compare_board_corners(board, ("ssd", "sgm"))
    rows = _read_rows(board / "comparison/board_correspondences.csv")
    for row in rows.values():
        assert int(row["valid_corners"]) == 1
        assert int(row["common_valid_corners"]) == 0
        assert row["common_rmse_px"] == row["common_plane_rmse_mm"] == ""
    assert float(rows["ssd"]["rmse_px"]) == 0
    assert float(rows["sgm"]["rmse_px"]) == 1


def test_all_missing_matches_have_no_plane_or_disparity_score(board):
    _write_samples(board, "ssd", [np.nan] * 8)
    with np.errstate(all="raise"):
        compare_board_corners(board, ("ssd",))
    row = _read_rows(board / "comparison/board_correspondences.csv")["ssd"]
    assert int(row["valid_corners"]) == 0
    assert row["plane_rmse_mm"] == row["rmse_px"] == row["bad_fraction_gt_1px"] == ""


def test_inconsistent_disparity_and_depth_masks_are_not_scored(board):
    _write_samples(board, "ssd", [1, 1, 1, 2, 1, 3, 1, np.nan])
    depth = np.load(board / "ssd/depth.npy", mmap_mode="r+")
    depth[0, 3] = np.nan
    with pytest.raises(ValueError, match="paired"):
        compare_board_corners(board, ("ssd",))
