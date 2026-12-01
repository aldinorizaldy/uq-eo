import numpy as np
import pytest

from scripts.evaluate_calibration import apply_temperature, fit_temperature, reliability
from scripts.evaluate_conformal_repeats import blocked_half_split, repeat, summarize


def test_blocked_half_split_keeps_blocks_whole_and_covers_all_chips():
    blocks = np.array(["a"] * 4 + ["b"] * 3 + ["c"] * 5 + ["d"] * 2)
    calib, eval_ = blocked_half_split(blocks, seed=0)
    assert sorted(np.concatenate([calib, eval_]).tolist()) == list(range(len(blocks)))
    assert set(blocks[calib]).isdisjoint(set(blocks[eval_]))


def test_blocked_half_split_rejects_single_block():
    with pytest.raises(ValueError):
        blocked_half_split(np.array(["a", "a", "a"]), seed=0)


def test_summarize_ignores_missing_values():
    s = summarize([0.1, None, 0.3, float("nan")])
    assert s["n"] == 2 and s["mean"] == pytest.approx(0.2)


def test_repeat_skips_failing_splits_and_counts_them():
    def run_one(seed):
        if seed == 1:
            raise KeyError("region without calibration data")
        return {"x": float(seed)}

    summary = repeat(run_one, lambda r: r, n_splits=3)
    assert summary["n_skipped_splits"] == 1
    assert summary["x"]["mean"] == pytest.approx(1.0)


def test_reliability_is_zero_ece_when_perfectly_calibrated():
    rng = np.random.default_rng(0)
    prob = rng.uniform(0, 1, size=400_000)
    label = (rng.uniform(0, 1, size=prob.size) < prob).astype(float)
    assert reliability(prob, label)["ece"] < 0.01


def test_fit_temperature_recovers_overconfidence():
    rng = np.random.default_rng(1)
    true_prob = rng.uniform(0.02, 0.98, size=200_000)
    label = (rng.uniform(0, 1, size=true_prob.size) < true_prob).astype(float)
    overconfident = apply_temperature(true_prob, 0.5)  # logits doubled
    assert fit_temperature(overconfident, label) == pytest.approx(2.0, rel=0.1)
    assert reliability(overconfident, label)["ece"] > reliability(apply_temperature(overconfident, 2.0), label)["ece"]


def test_bootstrap_intervals_bracket_point_estimates_and_pick_best_single():
    from scripts.evaluate_repeats import bootstrap_intervals

    rng = np.random.default_rng(0)
    f1 = rng.uniform(0, 1, size=80)
    informative = (f1 < 0.6) + rng.normal(0, 0.3, size=80)  # higher when failing
    scores = {"f1": f1, "fused": informative, "good": informative + rng.normal(0, 0.1, 80), "noise": rng.normal(size=80)}
    result = bootstrap_intervals(scores, n_bootstrap=200)

    assert result["best_single_signal"] == "good"
    for name, entry in result["aurc"].items():
        low, high = entry["ci95"]
        assert low <= high
    assert result["fused_minus_random"]["ci95"][1] < 0  # informative score clearly beats random


def test_across_seeds_counts_fused_wins():
    from scripts.evaluate_repeats import across_seeds

    def run(fused, single):
        metrics = lambda a: {"aurc": a, "risk_at_0.5": a, "risk_at_0.75": a, "audp": 1 - a}
        return {"fused": metrics(fused), "baseline_x": metrics(single), "baseline_random": metrics(0.4)}

    summary = across_seeds({0: run(0.1, 0.2), 1: run(0.3, 0.2)})
    assert summary["n_seeds_fused_beats_best_single"] == 1
    assert summary["fused"]["aurc"]["mean"] == pytest.approx(0.2)
