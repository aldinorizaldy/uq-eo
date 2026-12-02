"""Can post-hoc recalibration remove the burn-scar model's probability bias,
and does that fix its burned-area totals? (report §12.1, §11.2)

§12.1 found the burn-scar model's probabilities biased low (pixels given
~35% are burned ~53% of the time) and that temperature scaling -- a single
scaling of the logit -- cannot correct a shift. Here three post-hoc
corrections, all fitted on the validation split only and all model-agnostic,
are compared on the test split:
  - Platt scaling: p' = sigmoid(a * logit(p) + b), i.e. scale AND shift;
  - isotonic regression: any monotone remapping of p;
  - area-matching threshold: keep p, but choose the decision threshold at
    which the predicted event area on validation equals the true area.
Reported per model: calibration error (all pixels and uncertain pixels),
Brier score, pooled F1 and mean per-chip F1 at the decision threshold, and
predicted / true event area. Two area estimates are compared: counting
pixels above the threshold, and summing probabilities (the expected area,
unbiased if the probabilities are calibrated).

Area totals (burn scars): over N_SPLITS random halves of the test chips
(as in §12.2), a block bootstrap over 2-degree districts gives a 90%
interval on the half's total burned area for each estimator; reported is how
often that interval contains the true total.

The flood models are included for completeness: their validation chips come
from other continents, so any correction learned there must also transfer
across the geographic shift.

Run on the cluster (CPU only):
  python -m scripts.evaluate_recalibration --outputs-root outputs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from eouq.layers.l4_aggregation import spatial_block_bootstrap_interval
from scripts.evaluate_burn_scars_conformal import ALPHA_COVERAGE, grid_district_labels
from scripts.evaluate_calibration import EPS, MODELS, N_FIT_PIXELS, calibration_summary

N_SPLITS = 50
N_BOOTSTRAP = 1000
THRESHOLD_GRID = np.linspace(0.05, 0.95, 91)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def load_split(cache_path: str) -> dict:
    """Ensemble-mean event probability (n, H, W), masks and coords."""
    with np.load(cache_path, allow_pickle=True) as data:
        return {
            "prob": data["probs"][:, :, -1].mean(axis=0).astype(np.float64),
            "mask": data["mask"],
            "coords": data["coords"].astype(float),
        }


def valid_pixels(split: dict) -> tuple:
    valid = split["mask"] != -1
    return split["prob"][valid], (split["mask"][valid] == 1).astype(float)


def fit_recalibrators(prob: np.ndarray, label: np.ndarray, seed: int = 0) -> dict:
    """{name: callable p -> p'} fitted on validation pixels (subsampled)."""
    rng = np.random.default_rng(seed)
    if len(prob) > N_FIT_PIXELS:
        pick = rng.choice(len(prob), size=N_FIT_PIXELS, replace=False)
        prob, label = prob[pick], label[pick]
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(prob)[:, None], label)
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(prob, label)
    return {
        "uncalibrated": (lambda p: p, {}),
        "platt": (lambda p: 1.0 / (1.0 + np.exp(-(a * logit(p) + b))), {"slope": a, "intercept": b}),
        "isotonic": (lambda p: iso.predict(p.ravel()).reshape(p.shape), {}),
    }


def area_matching_threshold(prob: np.ndarray, label: np.ndarray) -> float:
    """Threshold at which predicted event area equals true area (on validation)."""
    target = label.sum()
    areas = np.array([(prob >= t).sum() for t in THRESHOLD_GRID])
    return float(THRESHOLD_GRID[int(np.argmin(np.abs(areas - target)))])


def segmentation_scores(prob: np.ndarray, mask: np.ndarray, threshold: float) -> dict:
    """Pooled F1, mean per-chip F1 (chips with any event or prediction), area ratios."""
    valid = mask != -1
    pred = (prob >= threshold) & valid
    true = (mask == 1) & valid
    tp = (pred & true).sum(axis=(1, 2)).astype(float)
    fp = (pred & ~true).sum(axis=(1, 2)).astype(float)
    fn = (~pred & true & valid).sum(axis=(1, 2)).astype(float)
    denom = 2 * tp + fp + fn
    chip_f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), np.nan)
    return {
        "pooled_f1": float(2 * tp.sum() / max(1.0, denom.sum())),
        "mean_chip_f1": float(np.nanmean(chip_f1)),
        "area_ratio_thresholded": float(pred.sum() / max(1, true.sum())),
        "area_ratio_expected": float((prob * valid).sum() / max(1, true.sum())),
    }


def area_total_coverage(prob: np.ndarray, mask: np.ndarray, coords: np.ndarray, threshold: float, n_splits: int = N_SPLITS) -> dict:
    """How often a district block-bootstrap interval on a random half's total
    contains the true total, for thresholded and expected-area estimates."""
    valid = mask != -1
    thresholded = ((prob >= threshold) & valid).sum(axis=(1, 2)).astype(float)
    expected = (prob * valid).sum(axis=(1, 2))
    true = ((mask == 1) & valid).sum(axis=(1, 2)).astype(float)
    districts = grid_district_labels(coords)
    out = {}
    for name, per_chip in (("thresholded", thresholded), ("expected", expected)):
        hits, ratios = [], []
        for seed in range(n_splits):
            idx = np.random.default_rng(seed).permutation(len(true))[len(true) // 2 :]
            interval = spatial_block_bootstrap_interval(per_chip[idx], districts[idx], ALPHA_COVERAGE, N_BOOTSTRAP, seed)
            truth = true[idx].sum()
            hits.append(interval["lower"] <= truth <= interval["upper"])
            ratios.append(interval["point_estimate"] / max(1.0, truth))
        out[name] = {"interval_contains_truth": float(np.mean(hits)), "mean_total_ratio": float(np.mean(ratios))}
    return out


def evaluate_model(val: dict, test: dict, with_area_totals: bool) -> dict:
    val_p, val_y = valid_pixels(val)
    test_p, test_y = valid_pixels(test)
    results = {}
    for name, (fn, params) in fit_recalibrators(val_p, val_y).items():
        test_prob = fn(test["prob"])
        r = {"params": params, **segmentation_scores(test_prob, test["mask"], 0.5)}
        summary = calibration_summary(fn(test_p), test_y)
        summary.pop("reliability_curve")
        r["calibration"] = summary
        if with_area_totals:
            r["area_totals"] = area_total_coverage(test_prob, test["mask"], test["coords"], 0.5)
        results[name] = r
    threshold = area_matching_threshold(val_p, val_y)
    r = {"threshold": threshold, **segmentation_scores(test["prob"], test["mask"], threshold)}
    if with_area_totals:
        r["area_totals"] = area_total_coverage(test["prob"], test["mask"], test["coords"], threshold)
    results["area_matching_threshold"] = r
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default="outputs")
    args = parser.parse_args()
    results = {}
    for name, cache in MODELS.items():
        cache_dir = os.path.join(args.outputs_root, cache)
        val, test = load_split(os.path.join(cache_dir, "val.npz")), load_split(os.path.join(cache_dir, "test.npz"))
        results[name] = evaluate_model(val, test, with_area_totals=name.startswith("burn"))
        del val, test
        for method, r in results[name].items():
            cal = r.get("calibration", {})
            print(
                f"{name:22s} {method:24s} F1={r['pooled_f1']:.3f} chipF1={r['mean_chip_f1']:.3f} "
                f"area thr={r['area_ratio_thresholded']:.2f} exp={r['area_ratio_expected']:.2f} "
                f"ECE={cal.get('ece', float('nan')):.4f} ECEunc={cal.get('ece_uncertain_pixels', float('nan')) or float('nan'):.4f} "
                f"{r.get('area_totals', '')} {r.get('threshold', '')}"
            )
    output = os.path.join(args.outputs_root, "recalibration_evaluation.json")
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", output)


if __name__ == "__main__":
    main()
