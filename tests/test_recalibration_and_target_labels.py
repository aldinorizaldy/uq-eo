import numpy as np
import pytest

from scripts.evaluate_recalibration import area_matching_threshold, fit_recalibrators, segmentation_scores
from scripts.evaluate_target_labels import labelled_target_curve


def test_platt_removes_a_shift_that_temperature_cannot():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0.01, 0.99, size=200_000)
    label = (rng.random(true_p.size) < true_p).astype(float)
    logit = np.log(true_p) - np.log1p(-true_p)
    biased = 1 / (1 + np.exp(-(logit - 1.0)))  # systematically too low
    fns = fit_recalibrators(biased, label)
    fixed = fns["platt"][0](biased)
    assert fns["platt"][1]["intercept"] == pytest.approx(1.0, abs=0.05)
    assert abs(fixed.mean() - label.mean()) < 0.01
    assert abs(fns["isotonic"][0](biased).mean() - label.mean()) < 0.01


def test_area_matching_threshold_and_scores():
    prob = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    label = np.array([0, 0, 0, 1, 1, 1, 1, 1], dtype=float)
    assert 0.3 < area_matching_threshold(prob, label) <= 0.4  # any threshold here predicts exactly 5 events
    mask = np.array([[[1, 0], [-1, 1]]])
    p = np.array([[[0.9, 0.2], [0.9, 0.3]]])
    s = segmentation_scores(p, mask, 0.5)
    assert s["pooled_f1"] == pytest.approx(2 / 3)
    assert s["area_ratio_thresholded"] == pytest.approx(0.5)
    assert s["area_ratio_expected"] == pytest.approx((0.9 + 0.2 + 0.3) / 2)


def _cache(n, seed):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(3, n, 2, 6, 6))
    probs = np.exp(logits) / np.exp(logits).sum(axis=2, keepdims=True)
    return {"probs": probs, "mask": rng.integers(0, 2, size=(n, 6, 6)).astype(np.int64)}


def test_labelled_target_curve_runs_and_reports_impossibility_below_four_chips():
    res = labelled_target_curve(_cache(12, 0), _cache(20, 1), n_splits=3, n_labelled=(0, 2, 6))
    assert set(res["in_region"]) == {"2", "6"}
    assert set(res["pooled"]) == {"0", "2", "6"}
    # With 2 calibration chips, B/(n+1) = 1/3 > alpha: never certifiable.
    assert res["in_region"]["2"]["fraction_no_certifiable_threshold"] == 1.0


def _burn_split(n, seed):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(3, n, 2, 8, 8)).astype(np.float32)
    probs = np.exp(logits) / np.exp(logits).sum(axis=2, keepdims=True)
    return {
        "probs": probs,
        "mask": rng.integers(-1, 2, size=(n, 8, 8)).astype(np.int64),
        "chip_id": np.array([f"c{seed}_{i}" for i in range(n)]),
        "embeddings": rng.normal(size=(n, 8)).astype(np.float32),
    }


def test_recalibrated_failure_evaluation_runs_all_variants():
    from scripts.evaluate_recalibrated_failures import VARIANTS, evaluate_run, per_chip_f1, remap_members

    splits = {"train": _burn_split(40, 0), "val": _burn_split(15, 1), "test": _burn_split(20, 2)}
    res = evaluate_run(splits)
    for v in VARIANTS:
        assert 0.0 <= res[v]["test_failure_rate"] <= 1.0
        assert np.isfinite(res[v]["fused"]["aurc"])
    assert res["uncalibrated"]["decision_threshold"] == 0.5
    # Remapping keeps the two classes summing to one.
    out = remap_members(splits["test"]["probs"], lambda p: p**2)
    np.testing.assert_allclose(out.sum(axis=2), 1.0, rtol=1e-6)
    # F1: one chip, 2 TP, 1 FP, 1 FN -> 4/6.
    prob = np.array([[[0.9, 0.9, 0.9, 0.1]]])
    mask = np.array([[[1, 1, 0, 1]]])
    assert per_chip_f1(prob, mask, 0.5)[0] == pytest.approx(4 / 6)
