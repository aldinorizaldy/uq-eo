import numpy as np
import pytest

from scripts.evaluate_area_intervals import area_interval_curve, interval, min_calibration_size
from scripts.evaluate_reference_choice import references, transfer_matrix


def test_min_calibration_size_for_90_percent_is_9():
    assert min_calibration_size(0.1) == 9
    assert min_calibration_size(0.2) == 4


def test_relative_interval_scales_with_prediction():
    pred_cal = np.array([10.0, 100.0, 1000.0] * 4)
    true_cal = pred_cal * 1.5
    lo, hi = interval(pred_cal, true_cal, np.array([10.0, 1000.0]), "relative", 0.1)
    assert hi[1] - lo[1] > 50 * (hi[0] - lo[0])
    lo_a, hi_a = interval(pred_cal, true_cal, np.array([10.0, 1000.0]), "absolute", 0.1)
    assert hi_a[0] - 10.0 == pytest.approx(hi_a[1] - 1000.0)  # same half-width (lower end clipped at zero area)


def _cache(n, seed):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(3, n, 2, 6, 6))
    probs = np.exp(logits) / np.exp(logits).sum(axis=2, keepdims=True)
    return {"probs": probs, "mask": rng.integers(-1, 2, size=(n, 6, 6)).astype(np.int64),
            "chip_id": np.array([f"c{seed}_{i}" for i in range(n)])}


def test_area_interval_curve_marks_small_calibration_sets_uncertifiable():
    res = area_interval_curve(_cache(12, 0), _cache(20, 1), n_splits=2, n_labelled=(5, 9))
    assert res["absolute"]["in_region_5"]["share_certifiable"] == 0.0
    assert res["absolute"]["in_region_9"]["share_certifiable"] == 1.0
    assert res["relative"]["elsewhere"]["share_certifiable"] == 1.0


def test_consensus_excludes_disagreement():
    hand = np.array([[[1, 0, 1, -1]]])
    radar = np.array([[[1, 1, 0, 0]]])
    refs = references(hand, radar)
    np.testing.assert_array_equal(refs["consensus"], [[[1, -1, -1, -1]]])
    np.testing.assert_array_equal(refs["radar"], [[[1, 1, 0, -1]]])


def test_transfer_matrix_runs():
    splits = {"train": _cache(30, 2), "val": _cache(10, 3), "test": _cache(15, 4)}
    rng = np.random.default_rng(9)
    radar = {s: rng.integers(-1, 2, size=d["mask"].shape).astype(np.int64) for s, d in splits.items()}
    res = transfer_matrix(splits, radar)
    assert len(res["transfer"]) == 9
    assert 0.0 <= res["share_valid_pixels_ambiguous"] <= 1.0
    assert len(res["vs_training_on_hand"]) == 6
