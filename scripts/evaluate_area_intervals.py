"""Can a coarser quantity be guaranteed in a new region? Conformal intervals
on each chip's flooded area (report §12.6, §14).

The pixel-level missed-flood guarantee cannot be certified for West Africa
with the labelled chips available (§12.6). A per-chip flooded-area interval
is a coarser target with a milder data requirement: a 90% split-conformal
interval needs at least 9 calibration chips (any chips, with or without
water), against ~16 water-containing chips for the pixel guarantee.

Per chip: predicted flooded area = valid pixels with ensemble-mean flood
probability >= 0.5; true area from the hand labels. Two nonconformity
scores:
  - absolute: |true - predicted| (pixels), a symmetric interval;
  - relative: |log(1 + true) - log(1 + predicted)|, an interval that scales
    with the predicted area.
Over N_SPLITS random splits of the African test chips into a pool and a
fixed evaluation half, intervals are calibrated (a) on the other
continents' chips, (b) on n labelled pool chips (in-region), (c) on both
(pooled). Reported: coverage of the true area on the evaluation chips,
interval width, and whether the calibration set is large enough to certify
the 90% level at all (with fewer than 9 chips the textbook interval is
unbounded; such cases are counted, not scored).

Run on the cluster (CPU only):
  python -m scripts.evaluate_area_intervals --outputs-root outputs
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

from eouq.layers.l3_guarantee import split_conformal_threshold
from scripts.evaluate_burn_scars_conformal import ALPHA_COVERAGE, load_cache
from scripts.evaluate_conformal_repeats import summarize

N_SPLITS = 50
N_LABELLED = (5, 9, 10, 15, 23)


def chip_areas(probs: np.ndarray, masks: np.ndarray, threshold: float = 0.5) -> tuple:
    """probs: (members, n, classes, H, W) -> predicted and true flooded pixels per chip."""
    event = probs[:, :, -1].mean(axis=0)
    valid = masks != -1
    pred = ((event >= threshold) & valid).sum(axis=(1, 2)).astype(float)
    true = ((masks == 1) & valid).sum(axis=(1, 2)).astype(float)
    return pred, true


def min_calibration_size(alpha: float) -> int:
    """Smallest n with ceil((n + 1)(1 - alpha)) <= n, i.e. a finite interval."""
    n = 1
    while math.ceil((n + 1) * (1 - alpha)) > n:
        n += 1
    return n


def interval(pred_cal, true_cal, pred_eval, score: str, alpha: float) -> tuple:
    if score == "absolute":
        q = split_conformal_threshold(np.abs(true_cal - pred_cal), alpha)
        return np.maximum(pred_eval - q, 0.0), pred_eval + q
    q = split_conformal_threshold(np.abs(np.log1p(true_cal) - np.log1p(pred_cal)), alpha)
    return np.maximum((1 + pred_eval) * np.exp(-q) - 1, 0.0), (1 + pred_eval) * np.exp(q) - 1


def area_interval_curve(val: dict, test: dict, n_splits: int = N_SPLITS, n_labelled=N_LABELLED, alpha: float = ALPHA_COVERAGE) -> dict:
    pv, tv = chip_areas(val["probs"], val["mask"])
    pt, tt = chip_areas(test["probs"], test["mask"])
    n_min = min_calibration_size(alpha)
    rec = {}
    for seed in range(n_splits):
        order = np.random.default_rng(seed).permutation(len(pt))
        pool, ev = order[: len(pt) // 2], order[len(pt) // 2 :]
        settings = {"elsewhere": (pv, tv)}
        for n in n_labelled:
            if n <= len(pool):
                lab = pool[:n]
                settings[f"in_region_{n}"] = (pt[lab], tt[lab])
                settings[f"pooled_{n}"] = (np.r_[pv, pt[lab]], np.r_[tv, tt[lab]])
        for name, (pc, tc) in settings.items():
            for score in ("absolute", "relative"):
                r = rec.setdefault(f"{name}|{score}", {"coverage": [], "median_width": [], "width_over_mean_true": [], "certifiable": []})
                ok = len(pc) >= n_min
                r["certifiable"].append(ok)
                if not ok:
                    continue
                lo, hi = interval(pc, tc, pt[ev], score, alpha)
                r["coverage"].append(float(np.mean((tt[ev] >= lo) & (tt[ev] <= hi))))
                r["median_width"].append(float(np.median(hi - lo)))
                r["width_over_mean_true"].append(float(np.mean(hi - lo) / max(1.0, tt[ev].mean())))
    out = {"target_coverage": 1 - alpha, "min_calibration_chips": n_min, "n_splits": n_splits,
           "n_val_chips": int(len(pv)), "n_eval_chips": int(len(pt) - len(pt) // 2),
           "share_test_chips_with_water": float(np.mean(tt > 0))}
    for key, r in rec.items():
        name, score = key.split("|")
        cov = np.array(r["coverage"])
        out.setdefault(score, {})[name] = {
            "share_certifiable": float(np.mean(r["certifiable"])),
            "coverage": summarize(list(cov)),
            "share_splits_coverage_at_least_target": float(np.mean(cov >= 1 - alpha)) if cov.size else None,
            "median_width_pixels": summarize(r["median_width"]),
            "mean_width_over_mean_true_area": summarize(r["width_over_mean_true"]),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    args = parser.parse_args()
    results = {}
    for model in ("prithvi", "unet"):
        cache_dir = os.path.join(args.outputs_root, f"sen1floods11_cache_{model}")
        val, test = load_cache(os.path.join(cache_dir, "val.npz")), load_cache(os.path.join(cache_dir, "test.npz"))
        results[model] = area_interval_curve(val, test, args.n_splits)
        del val, test
        for score in ("absolute", "relative"):
            for name, r in results[model][score].items():
                c = r["coverage"]
                print(f"{model:8s} {score:8s} {name:14s} cert={r['share_certifiable']:.2f} cov={c.get('mean', float('nan')):.3f} "
                      f">=90%:{r['share_splits_coverage_at_least_target']} width/true={r['mean_width_over_mean_true_area'].get('mean', float('nan')):.2f}")
    output = os.path.join(args.outputs_root, "area_intervals_evaluation.json")
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", output)


if __name__ == "__main__":
    main()
