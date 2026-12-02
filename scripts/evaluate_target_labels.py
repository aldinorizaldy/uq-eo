"""How many labelled chips from a new region make the missed-flood guarantee
hold there? (report §12.2, §12.5)

Calibrated on other continents, conformal risk control misses ~29% of West
African flood pixels against a 20% target, and re-weighting cannot repair
it (§12.5). The remaining option is to label some chips in the new region.
For each of N_SPLITS random splits, the African test chips are divided into
a fixed evaluation half and a pool; the first n pool chips are "labelled"
and used for calibration, for n in N_LABELLED. Two strategies:
  - in_region: calibrate on the n labelled African chips only;
  - pooled:    calibrate on the other-continent chips plus the n African chips.
Reported per n: mean missed-flood rate on the evaluation half, the share of
splits meeting the target, how often no threshold could be certified (the
fallback to the most permissive threshold), and the costs (false-alarm rate,
predicted / true flood area).

Conformal risk control can only certify a threshold when the finite-sample
term B / (n + 1) is within the budget alpha (B = 1 for a rate), i.e. with at
least 1/alpha - 1 = 4 calibration chips that contain water.

Run on the cluster (CPU only):
  python -m scripts.evaluate_target_labels --outputs-root outputs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from eouq.layers.l3_guarantee import conformal_risk_control_threshold
from scripts.evaluate_burn_scars_conformal import ALPHA_FNR, LAMBDA_GRID, chip_mean_probs, load_cache, per_chip_fnr
from scripts.evaluate_conformal_repeats import summarize
from scripts.evaluate_covariates import guarantee_cost

N_SPLITS = 50
N_LABELLED = (0, 2, 4, 6, 8, 10, 15, 20, 23)


def risk_control_lambda(mean_probs: np.ndarray, masks: np.ndarray) -> dict:
    has_water = np.array([(m == 1).any() for m in masks])
    if not has_water.any():
        return {"lambda": float(LAMBDA_GRID[-1]), "n_water_chips": 0}
    event_prob = mean_probs[has_water, -1]
    lam = conformal_risk_control_threshold(
        lambda lam: per_chip_fnr(event_prob, masks[has_water], lam), ALPHA_FNR, LAMBDA_GRID
    )
    return {"lambda": lam, "n_water_chips": int(has_water.sum())}


def labelled_target_curve(val: dict, test: dict, n_splits: int = N_SPLITS, n_labelled=N_LABELLED) -> dict:
    val_mp, test_mp = chip_mean_probs(val["probs"]), chip_mean_probs(test["probs"])
    n_test = len(test_mp)
    per = {}
    for seed in range(n_splits):
        order = np.random.default_rng(seed).permutation(n_test)
        pool, eval_idx = order[: n_test // 2], order[n_test // 2 :]
        eval_mp, eval_masks = test_mp[eval_idx], test["mask"][eval_idx]
        for n in n_labelled:
            if n > len(pool):
                continue
            lab = pool[:n]
            fits = {"pooled": risk_control_lambda(np.concatenate([val_mp, test_mp[lab]]), np.concatenate([val["mask"], test["mask"][lab]]))}
            if n > 0:
                fits["in_region"] = risk_control_lambda(test_mp[lab], test["mask"][lab])
            for method, fit in fits.items():
                rec = per.setdefault(method, {}).setdefault(n, {"fnr": [], "false_alarm_rate": [], "area_ratio": [], "lambda": [], "n_water_chips": []})
                for key, value in {**guarantee_cost(eval_mp, eval_masks, fit["lambda"]), **fit}.items():
                    rec[key].append(value)
    out = {"alpha_fnr_target": ALPHA_FNR, "n_splits": n_splits, "n_eval_chips": n_test - n_test // 2}
    for method, by_n in per.items():
        out[method] = {}
        for n, vals in sorted(by_n.items()):
            fnr = np.array(vals["fnr"])
            out[method][str(n)] = {
                **{key: summarize(v) for key, v in vals.items()},
                "fraction_splits_meeting_target": float(np.mean(fnr <= ALPHA_FNR)),
                "fraction_no_certifiable_threshold": float(np.mean(np.isclose(vals["lambda"], LAMBDA_GRID[-1]))),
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
        results[model] = labelled_target_curve(val, test, args.n_splits)
        del val, test
        for method in ("pooled", "in_region"):
            for n, r in results[model][method].items():
                print(
                    f"{model:8s} {method:9s} n={n:>2s} FNR={r['fnr']['mean']:.3f} meet={r['fraction_splits_meeting_target']:.2f} "
                    f"nocert={r['fraction_no_certifiable_threshold']:.2f} FAR={r['false_alarm_rate']['mean']:.4f} "
                    f"area={r['area_ratio']['mean']:.2f} water_chips={r['n_water_chips']['mean']:.1f}"
                )
    output = os.path.join(args.outputs_root, "target_labels_evaluation.json")
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", output)


if __name__ == "__main__":
    main()
