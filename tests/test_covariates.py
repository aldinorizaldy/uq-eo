import math

import numpy as np
import pytest

from scripts.evaluate_covariates import (
    SIGNAL_SETS,
    covariate_extremity,
    failure_prediction,
    rank_descriptors,
    select,
    separability,
    shift_guarantee,
    spatial_rarity,
)
from scripts.extract_covariates import DEM_RES_DEG, METRES_PER_DEG_LAT, dem_tile_names, terrain_features


def test_dem_tile_names_cover_box_across_hemispheres():
    assert dem_tile_names(-118.6, 34.2, -118.5, 34.3) == ["N34_00_W119"]
    assert sorted(dem_tile_names(-0.1, -0.1, 0.1, 0.1)) == sorted(["S01_00_W001", "S01_00_E000", "N00_00_W001", "N00_00_E000"])
    # A box ending exactly on a tile edge does not pull in the next tile.
    assert dem_tile_names(10.5, 45.5, 11.0, 46.0) == ["N45_00_E010"]


def test_terrain_features_flat_and_ramp():
    flat = terrain_features(np.full((50, 50), 120.0), lat_centre=0.0)
    np.testing.assert_allclose(flat, [120.0, 0.0, 0.0, 0.0, 0.0, 1.0])

    # North-south ramp rising 1 m per metre along y -> 45 degree slope everywhere.
    dy = DEM_RES_DEG * METRES_PER_DEG_LAT
    ramp = np.arange(40)[:, None] * dy * np.ones((1, 40))
    feats = terrain_features(ramp, lat_centre=30.0)
    assert feats[3] == pytest.approx(45.0, abs=1e-6)
    assert feats[5] == 0.0


def test_covariate_extremity_handles_nan():
    ref = np.array([[1.0, np.nan], [2.0, 1.0], [3.0, 2.0], [4.0, 3.0]])
    query = np.array([[2.0, np.nan], [100.0, 2.0]])
    ext = covariate_extremity(query, ref)
    assert ext[0, 1] == 1.0  # missing covariate -> maximally unusual
    assert ext[1, 0] == 1.0  # beyond every reference value
    assert ext[0, 0] == pytest.approx(0.0)  # rank 0.5 = median
    assert 0.0 <= ext[1, 1] <= 1.0


def test_spatial_rarity_leave_one_out():
    ref = np.array([[0.0, 0.0], [0.0, 0.1], [3.0, 3.0]])
    loo = spatial_rarity(ref, ref, bandwidth=1.0, query_in_reference=True)
    full = spatial_rarity(ref, ref, bandwidth=1.0, query_in_reference=False)
    assert np.all(loo > full)  # removing self makes every chip look rarer
    assert loo[2] > loo[0]  # the isolated chip is the rarest
    far = spatial_rarity(np.array([[50.0, 50.0]]), ref, bandwidth=1.0, query_in_reference=False)
    assert far[0] >= loo.max()  # far chip is at least as rare (density may hit the floor)


def test_rank_descriptors_bounded_and_nan_safe():
    src = np.array([[1.0, 5.0], [2.0, np.nan], [1000.0, 7.0]])
    tgt = np.array([[3.0, 6.0]])
    s, t = rank_descriptors(src, tgt)
    assert s.shape == (3, 2) and t.shape == (1, 2)
    assert np.all((s >= 0) & (s <= 1)) and np.all(np.isfinite(s))


def test_separability_detects_obvious_shift():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(40, 2)), rng.normal(size=(40, 2)) + 5.0
    assert separability(a, b) > 0.95
    assert separability(a, rng.normal(size=(40, 2))) < 0.8


def test_select_partitions_signals():
    signals = {"train": {"roi_entropy": 1, "ui_a": 2, "ui_mean_extremity": 3, "ui_spatial_rarity": 4}}
    assert set(select(signals, "model", [])["train"]) == {"roi_entropy"}
    assert set(select(signals, "model+ui_summary", [])["train"]) == {"roi_entropy", "ui_mean_extremity", "ui_spatial_rarity"}
    assert set(select(signals, "ui_only", [])["train"]) == {"ui_a", "ui_mean_extremity", "ui_spatial_rarity"}
    assert len(select(signals, "model+ui_all", [])["train"]) == 4


def _cache(n, prefix, seed):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(3, n, 2, 6, 6))
    probs = np.exp(logits) / np.exp(logits).sum(axis=2, keepdims=True)
    return {
        "probs": probs,
        "mask": rng.integers(0, 2, size=(n, 6, 6)).astype(np.int64),
        "chip_id": np.array([f"{prefix}_{i}" for i in range(n)]),
        "f1": rng.random(n),
    }


def _table(splits, seed=0):
    rng = np.random.default_rng(seed)
    ids = [str(c) for s in splits.values() for c in s["chip_id"]]
    cov = rng.normal(size=(len(ids), 3))
    cov[0, 2] = np.nan
    return {
        "index": {c: i for i, c in enumerate(ids)},
        "coords": rng.normal(size=(len(ids), 2)) * 5,
        "names": ["elevation_mean", "slope_mean", "run_mm_syr"],
        "covariates": cov,
    }


def test_failure_prediction_end_to_end():
    splits = {"train": _cache(40, "tr", 0), "val": _cache(12, "va", 1), "test": _cache(20, "Ghana", 2)}
    res = failure_prediction(splits, _table(splits))
    for s in SIGNAL_SETS:
        assert math.isfinite(res[s]["fused"]["aurc"])
    assert not any(n.startswith("ui_") for n in res["model"]["feature_names"])
    assert all(n.startswith("ui_") for n in res["ui_only"]["feature_names"])
    for s in SIGNAL_SETS[1:]:
        lo, hi = res["aurc_change_vs_model_signals"][s]["ci95"]
        assert lo <= hi


def test_shift_guarantee_end_to_end():
    splits = {"val": _cache(16, "USA", 3), "test": _cache(20, "Ghana", 4)}
    res = shift_guarantee(splits["val"], splits["test"], _table(splits), n_splits=3)
    for name in ("unweighted", "model_outputs", "covariates", "both"):
        assert 0.0 <= res[name]["fraction_splits_meeting_target"] <= 1.0
    assert set(res["separability_auroc"]) == {"model_outputs", "covariates", "both"}


def test_shift_guarantee_reports_placebo_and_costs():
    splits = {"val": _cache(16, "USA", 5), "test": _cache(20, "Ghana", 6)}
    res = shift_guarantee(splits["val"], splits["test"], _table(splits), n_splits=2)
    for name in ("covariates_shuffled_weights", "both_shuffled_weights"):
        assert name in res
    for key in ("false_alarm_rate", "area_ratio", "lambda", "ess"):
        assert key in res["covariates"]
    assert 0.0 <= res["unweighted"]["fraction_at_lowest_threshold"] <= 1.0
    # Shuffling permutes the same weights, so the effective sample size is unchanged.
    assert res["covariates_shuffled_weights"]["ess"]["mean"] == pytest.approx(res["covariates"]["ess"]["mean"])


def test_joint_rarity_flags_unusual_combination():
    from scripts.evaluate_covariates import joint_rarity

    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    ref = np.stack([a, a + 0.05 * rng.normal(size=200)], axis=1)  # two strongly correlated covariates
    typical = np.array([[1.0, 1.0]])
    odd_combo = np.array([[1.0, -1.0]])  # each value typical on its own, combination unseen
    assert joint_rarity(odd_combo, ref)[0] > 3 * joint_rarity(typical, ref)[0]
    loo = joint_rarity(ref, ref, query_in_reference=True)
    assert np.all(loo > 0)  # self-distance excluded


def test_select_joint_sets():
    signals = {"train": {"roi_entropy": 1, "ui_a": 2, "ui_mean_extremity": 3, "ui_joint_rarity": 5}}
    assert set(select(signals, "model+ui_joint", [])["train"]) == {"roi_entropy", "ui_joint_rarity"}
    assert set(select(signals, "ui_joint_only", [])["train"]) == {"ui_joint_rarity"}
    assert "ui_joint_rarity" not in select(signals, "model+ui_all", [])["train"]
    assert "ui_joint_rarity" not in select(signals, "ui_only", [])["train"]
