"""Input-level uncertainty (U_I): does knowing how unusual a chip's
geophysical setting is help predict model failure, and help the shifted
flood guarantee?

U_I signals per chip (SHRUG-FM L0), computed against a reference set = the
training chips of the same task (the same pretraining proxy used for U_E):
  - ui_<covariate>: extremity of the chip's covariate percentile rank,
    |rank - 0.5| * 2 (0 = median setting, 1 = beyond every reference chip).
    Missing covariate (no HydroATLAS basin, i.e. open water) -> 1.
  - ui_mean_extremity: mean over covariates.
  - ui_spatial_rarity: -log of a Gaussian KDE density of reference-chip
    locations at the chip (bandwidth KDE_BANDWIDTH_DEG; training chips are
    scored leave-one-out so they are not trivially "typical").
  - ui_joint_rarity: mean distance to the JOINT_K nearest reference chips in
    the joint (robustly standardised) covariate space -- multivariate rarity,
    evaluated only in its own signal sets ("model+ui_joint", "ui_joint_only")
    so the per-covariate results stay comparable.

Analyses:
  1. Failure prediction: the tree fusion is refitted with four signal sets
     -- model signals only (U_T [+U_E], the existing result), model + U_I
     summary (mean extremity, spatial rarity), model + all U_I signals, and
     U_I only -- and each is scored on the test chips (AURC etc.). Paired
     bootstrap over test chips gives 95% intervals on the AURC change from
     adding U_I.
  2. How different is the shifted region? Mean U_I extremity per split, and
     the cross-validated AUROC of a classifier separating calibration chips
     (other continents) from the held-out African chips, using covariates vs
     using model-output descriptors.
  3. Flood FNR guarantee under shift: weighted conformal risk control with
     domain-classifier weights from model-output descriptors (as in §12.2),
     from covariates, and from both, over N_SPLITS random 50/50 splits of the
     African chips (calibration from other continents, evaluation on one half).

Run on the cluster (CPU only):
  python -m scripts.evaluate_covariates --outputs-root outputs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eouq.layers.l0_input import covariate_percentile_rank, spatial_kde_density
from eouq.layers.l3_guarantee import domain_classifier_weights, effective_sample_size, weighted_conformal_risk_control_threshold
from scripts.evaluate_burn_scars_conformal import ALPHA_FNR, LAMBDA_GRID, chip_mean_probs, per_chip_fnr
from scripts.evaluate_conformal_repeats import summarize
from scripts.evaluate_repeats import N_BOOTSTRAP, model_caches, selective_aurc
from scripts.evaluate_sen1floods11 import TAU, common_valid_test_chips, fuse_and_score, load_cache, model_signals
from scripts.evaluate_sen1floods11_conformal import _mean_fnr, chip_shift_features

KDE_BANDWIDTH_DEG = 1.0
N_SPLITS = 50
SIGNAL_SETS = ("model", "model+ui_summary", "model+ui_all", "ui_only", "model+ui_joint", "ui_joint_only")
JOINT = "ui_joint_rarity"


# ----------------------------------------------------------------- covariates


def load_covariate_table(path: str) -> dict:
    with np.load(path, allow_pickle=True) as data:
        return {
            "index": {str(cid): i for i, cid in enumerate(data["chip_id"])},
            "coords": data["coords"].astype(float),
            "names": [str(n) for n in data["feature_names"]],
            "covariates": data["covariates"].astype(float),
        }


def align(table: dict, chip_ids) -> tuple:
    """(covariates, coords) rows for `chip_ids`, in that order."""
    missing = [str(c) for c in chip_ids if str(c) not in table["index"]]
    if missing:
        raise KeyError(f"{len(missing)} chips have no covariates, e.g. {missing[:3]}")
    rows = np.array([table["index"][str(c)] for c in chip_ids])
    return table["covariates"][rows], table["coords"][rows]


def covariate_extremity(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """|percentile rank - 0.5| * 2 per covariate, ignoring NaN reference values;
    a NaN query value is maximally extreme (1)."""
    out = np.ones_like(query, dtype=float)
    for j in range(query.shape[1]):
        ref = reference[:, j][np.isfinite(reference[:, j])]
        ok = np.isfinite(query[:, j])
        if len(ref) and ok.any():
            ranks = covariate_percentile_rank(query[ok, j : j + 1], ref[:, None])[:, 0]
            out[ok, j] = np.abs(ranks - 0.5) * 2.0
    return out


def spatial_rarity(query_coords: np.ndarray, reference_coords: np.ndarray, bandwidth: float, query_in_reference: bool) -> np.ndarray:
    """-log KDE density of reference locations; leave-one-out when the query
    chips ARE the reference chips (row i of query == row i of reference)."""
    n_ref, n_dims = reference_coords.shape
    density = spatial_kde_density(query_coords, reference_coords, bandwidth)
    if query_in_reference:
        self_term = 1.0 / ((2 * np.pi) ** (n_dims / 2) * bandwidth**n_dims)
        density = (density * n_ref - self_term) / (n_ref - 1)
    return -np.log(np.maximum(density, 1e-12))


JOINT_K = 10


def joint_rarity(query: np.ndarray, reference: np.ndarray, k: int = JOINT_K, query_in_reference: bool = False) -> np.ndarray:
    """Multivariate rarity: mean distance to the k nearest reference chips in
    the joint covariate space, each covariate robustly standardised by the
    reference median and interquartile range (missing values -> median).
    Unlike per-covariate percentile ranks, this flags chips whose
    *combination* of attributes is unfamiliar even when each attribute alone
    is typical. Leave-one-out when the query chips are the reference chips."""
    med = np.nanmedian(reference, axis=0)
    iqr = np.nanpercentile(reference, 75, axis=0) - np.nanpercentile(reference, 25, axis=0)
    scale = np.where(iqr > 0, iqr, np.nanstd(reference, axis=0))
    scale = np.where(scale > 0, scale, 1.0)

    def standardise(x):
        z = (x - med) / scale
        return np.where(np.isfinite(z), z, 0.0)

    q, r = standardise(query), standardise(reference)
    dist = np.sqrt(((q[:, None, :] - r[None, :, :]) ** 2).sum(axis=-1))
    if query_in_reference:
        np.fill_diagonal(dist, np.inf)
    k = min(k, r.shape[0] - int(query_in_reference))
    return np.sort(dist, axis=1)[:, :k].mean(axis=1)


def input_signals(covariates: dict, coords: dict, names: list, bandwidth: float = KDE_BANDWIDTH_DEG) -> dict:
    """covariates/coords: {split: array}. Reference = the train split."""
    ref_x, ref_c = covariates["train"], coords["train"]
    signals = {}
    for split in covariates:
        ext = covariate_extremity(covariates[split], ref_x)
        sig = {f"ui_{name}": ext[:, j] for j, name in enumerate(names)}
        sig["ui_mean_extremity"] = ext.mean(axis=1)
        sig["ui_spatial_rarity"] = spatial_rarity(coords[split], ref_c, bandwidth, query_in_reference=(split == "train"))
        sig["ui_joint_rarity"] = joint_rarity(covariates[split], ref_x, query_in_reference=(split == "train"))
        signals[split] = sig
    return signals


def select(signals: dict, signal_set: str, model_names: list) -> dict:
    ui_summary = ("ui_mean_extremity", "ui_spatial_rarity")
    def keep(name):
        if signal_set == "ui_joint_only":
            return name == JOINT
        if signal_set == "model+ui_joint":
            return not name.startswith("ui_") or name == JOINT
        if name == JOINT:
            return False  # the joint signal is evaluated only in its own sets (added after §12.5)
        is_ui = name.startswith("ui_")
        if signal_set == "model":
            return not is_ui
        if signal_set == "model+ui_summary":
            return (not is_ui) or name in ui_summary
        if signal_set == "model+ui_all":
            return True
        return is_ui  # ui_only
    return {split: {k: v for k, v in sig.items() if keep(k)} for split, sig in signals.items()}


# ------------------------------------------------------------------ analyses


def paired_bootstrap(f1: np.ndarray, base: np.ndarray, other: np.ndarray, tau: float = TAU, n_bootstrap: int = N_BOOTSTRAP, seed: int = 0) -> dict:
    """AURC(other) - AURC(base) on the same chips; negative = `other` better."""
    point = selective_aurc(other, f1, tau) - selective_aurc(base, f1, tau)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(f1), size=len(f1))
        diffs.append(selective_aurc(other[idx], f1[idx], tau) - selective_aurc(base[idx], f1[idx], tau))
    return {
        "point": float(point),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "fraction_resamples_better": float(np.mean(np.array(diffs) < 0)),
    }


def failure_prediction(splits: dict, table: dict, eval_chip_ids: set = None, tau: float = TAU) -> dict:
    base = model_signals(splits["train"], splits["val"], splits["test"])
    model_names = sorted(base["train"])
    covs, coords = {}, {}
    for split, data in splits.items():
        covs[split], coords[split] = align(table, data["chip_id"])
    ui = input_signals(covs, coords, table["names"])
    signals = {split: {**base[split], **ui[split]} for split in splits}
    f1 = {split: data["f1"] for split, data in splits.items()}

    results, scores = {}, {}
    for signal_set in SIGNAL_SETS:
        r = fuse_and_score(select(signals, signal_set, model_names), f1, splits["test"]["chip_id"], tau, eval_chip_ids, return_scores=True)
        scores[signal_set] = r.pop("scores")
        results[signal_set] = r
    test_f1 = scores["model"]["f1"]
    results["aurc_change_vs_model_signals"] = {
        s: paired_bootstrap(test_f1, scores["model"]["fused"], scores[s]["fused"], tau) for s in SIGNAL_SETS[1:]
    }
    results["mean_extremity_by_split"] = {s: float(ui[s]["ui_mean_extremity"].mean()) for s in splits}
    results["spatial_rarity_by_split"] = {s: float(np.median(ui[s]["ui_spatial_rarity"])) for s in splits}
    # Training-free shift detection: does the signal score test chips above
    # validation chips? (Floods: West Africa vs other continents; burn scars:
    # a random split, so ~0.5 is expected.)
    results["shift_detection_auroc_test_vs_val"] = {
        name: float(roc_auc_score(np.r_[np.zeros(len(ui["val"][name])), np.ones(len(ui["test"][name]))], np.r_[ui["val"][name], ui["test"][name]]))
        for name in ("ui_mean_extremity", "ui_spatial_rarity", JOINT)
    }
    results["joint_rarity_by_split"] = {s: float(np.median(ui[s][JOINT])) for s in splits}
    return results


def across_seeds(per_seed: dict) -> dict:
    """per_seed: {seed: failure_prediction result}. Fused AURC per signal set
    across training seeds, and in how many seeds adding U_I lowered it."""
    out = {"seeds": sorted(per_seed)}
    for s in SIGNAL_SETS:
        out[s] = summarize([r[s]["fused"]["aurc"] for r in per_seed.values()])
    for s in SIGNAL_SETS[1:]:
        out[f"n_seeds_{s}_beats_model"] = int(sum(r[s]["fused"]["aurc"] < r["model"]["fused"]["aurc"] for r in per_seed.values()))
    return out


def rank_descriptors(source: np.ndarray, target: np.ndarray) -> tuple:
    """Rank-transform covariates against the pooled source+target chips (robust
    to heavy tails such as population density); NaN -> pooled median rank."""
    pooled = np.concatenate([source, target])
    pooled = np.where(np.isfinite(pooled), pooled, np.nanmedian(pooled, axis=0))
    ranks = np.argsort(np.argsort(pooled, axis=0, kind="stable"), axis=0) / max(1, len(pooled) - 1)
    return ranks[: len(source)], ranks[len(source):]


def separability(source: np.ndarray, target: np.ndarray, seed: int = 0) -> float:
    """Cross-validated AUROC of a logistic domain classifier (0.5 = the two
    sets are indistinguishable from these descriptors)."""
    x = np.concatenate([source, target])
    y = np.r_[np.zeros(len(source)), np.ones(len(target))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    prob = cross_val_predict(clf, x, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, prob))


def weighted_lambda(val_mp: np.ndarray, val_masks: np.ndarray, source: np.ndarray, target: np.ndarray, permute_seed: int = None) -> dict:
    """Weighted conformal risk control threshold (same estimator as
    scripts.evaluate_sen1floods11_conformal). With `permute_seed`, the
    calibration weights are randomly reassigned among calibration chips: a
    placebo with the same weight distribution, effective sample size and test
    weight, but no link between a chip's weight and its resemblance to the
    target. Any FNR gain the real weights show beyond this placebo comes from
    targeting similar chips, not just from the smaller effective sample."""
    source_w, target_w = domain_classifier_weights(source, target)
    if permute_seed is not None:
        source_w = np.random.default_rng(permute_seed).permutation(source_w)
    event_prob = val_mp[:, -1, :, :]
    has_positive = np.array([(m == 1).any() for m in val_masks])
    lam = weighted_conformal_risk_control_threshold(
        lambda lam: per_chip_fnr(event_prob[has_positive], val_masks[has_positive], lam),
        ALPHA_FNR,
        LAMBDA_GRID,
        weights=source_w[has_positive],
        test_weight=float(target_w.mean()),
    )
    return {"lambda": lam, "ess": effective_sample_size(source_w[has_positive])}


def guarantee_cost(mean_probs: np.ndarray, masks: np.ndarray, lam: float) -> dict:
    """What a threshold costs on the evaluation chips: mean per-chip FNR, pooled
    false-alarm rate on non-flood pixels, and predicted / true flood area."""
    pred = mean_probs[:, -1, :, :] >= lam
    valid = masks != -1
    true, pred_v = masks[valid] == 1, pred[valid]
    return {
        "fnr": _mean_fnr(mean_probs, masks, lam),
        "false_alarm_rate": float((pred_v & ~true).sum() / max(1, (~true).sum())),
        "area_ratio": float(pred_v.sum() / max(1, true.sum())),
    }


def shift_guarantee(val: dict, test: dict, table: dict, n_splits: int = N_SPLITS) -> dict:
    val_mp, test_mp = chip_mean_probs(val["probs"]), chip_mean_probs(test["probs"])
    val_cov, _ = align(table, val["chip_id"])
    test_cov, _ = align(table, test["chip_id"])
    val_rank, test_rank = rank_descriptors(val_cov, test_cov)
    val_out, test_out = chip_shift_features(val_mp), chip_shift_features(test_mp)
    descriptors = {
        "model_outputs": (val_out, test_out),
        "covariates": (val_rank, test_rank),
        "both": (np.hstack([val_out, val_rank]), np.hstack([test_out, test_rank])),
    }
    result = {"alpha_fnr_target": ALPHA_FNR, "separability_auroc": {k: separability(*v) for k, v in descriptors.items()}}

    methods = ["unweighted", *descriptors, *(f"{d}_shuffled_weights" for d in ("covariates", "both"))]
    per = {m: {"fnr": [], "false_alarm_rate": [], "area_ratio": [], "lambda": [], "ess": []} for m in methods}
    zeros_src, zeros_tgt = np.zeros((len(val_mp), 1)), np.zeros((len(test_mp), 1))
    for seed in range(n_splits):
        order = np.random.default_rng(seed).permutation(len(test_mp))
        eval_idx = order[len(order) // 2 :]
        eval_mp, eval_masks = test_mp[eval_idx], test["mask"][eval_idx]
        fits = {"unweighted": weighted_lambda(val_mp, val["mask"], zeros_src, zeros_tgt[eval_idx])}
        for name, (src, tgt) in descriptors.items():
            fits[name] = weighted_lambda(val_mp, val["mask"], src, tgt[eval_idx])
        for name in ("covariates", "both"):
            src, tgt = descriptors[name]
            fits[f"{name}_shuffled_weights"] = weighted_lambda(val_mp, val["mask"], src, tgt[eval_idx], permute_seed=seed)
        for name, fit in fits.items():
            for key, value in {**guarantee_cost(eval_mp, eval_masks, fit["lambda"]), **fit}.items():
                per[name][key].append(value)
    for name, vals in per.items():
        fnr = np.array(vals["fnr"])
        result[name] = {key: summarize(v) for key, v in vals.items()}
        result[name]["fraction_splits_meeting_target"] = float(np.mean(fnr <= ALPHA_FNR))
        result[name]["fraction_at_lowest_threshold"] = float(np.mean(np.isclose(vals["lambda"], LAMBDA_GRID[-1])))
    result["n_splits"] = n_splits
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    args = parser.parse_args()
    root = args.outputs_root
    results = {"kde_bandwidth_deg": KDE_BANDWIDTH_DEG}

    def splits_of(cache_dir):
        return {s: load_cache(os.path.join(cache_dir, f"{s}.npz")) for s in ("train", "val", "test")}

    table = load_covariate_table(os.path.join(root, "covariates", "burn_scars.npz"))
    results["covariate_names"] = table["names"]
    results["burn_scars"] = {"failure_prediction": failure_prediction(splits_of(os.path.join(root, "burn_scars_cache")), table)}
    print(json.dumps(results["burn_scars"], indent=1)[:3000])

    table = load_covariate_table(os.path.join(root, "covariates", "sen1floods11.npz"))
    flood_dirs = {m: os.path.join(root, f"sen1floods11_cache_{m}") for m in ("prithvi", "unet")}
    common = common_valid_test_chips(list(flood_dirs.values()))
    for model, cache_dir in flood_dirs.items():
        splits = splits_of(cache_dir)
        results[f"sen1floods11_{model}"] = {
            "failure_prediction": failure_prediction(splits, table, eval_chip_ids=common),
            "shift_guarantee": shift_guarantee(splits["val"], splits["test"], table, args.n_splits),
        }
        del splits
        print(json.dumps(results[f"sen1floods11_{model}"], indent=1)[:3000])

    # Training-seed replicates (ensembles retrained with other seeds), if cached.
    caches = model_caches(root)
    for task, model, key in (("burn_scars", "ssl4eo", "burn_scars"), ("sen1floods11", "unet", "sen1floods11_unet")):
        seeds = caches[task][model]
        if len(seeds) < 2:
            continue
        table = load_covariate_table(os.path.join(root, "covariates", f"{task}.npz"))
        per_seed = {0: results[key]["failure_prediction"]}
        for seed, cache_dir in sorted(seeds.items()):
            if seed == 0:
                continue
            eval_ids = common if task == "sen1floods11" else None
            per_seed[seed] = failure_prediction(splits_of(cache_dir), table, eval_chip_ids=eval_ids)
        results[key]["across_seeds"] = across_seeds(per_seed)
        print(key, json.dumps(results[key]["across_seeds"], indent=1))

    output = os.path.join(root, "covariates_evaluation.json")
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", output)


if __name__ == "__main__":
    main()
