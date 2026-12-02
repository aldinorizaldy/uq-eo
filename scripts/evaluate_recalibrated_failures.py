"""Failure prediction for the recalibrated burn-scar model (report §12.7, §7).

§12.7 showed that recalibrating the burn-scar model's probabilities (or
lowering its decision threshold) removes its systematic under-prediction and
raises per-chip F1. That changes which chips count as failures (F1 < 0.6),
and the uncertainty signals computed from the probabilities. This script
repeats the failure-prediction evaluation of §7/§12.3 for four versions of
the same ensemble, for the original run and every available training seed:

  - uncalibrated: probabilities as produced, decision threshold 0.5;
  - platt / isotonic: the correction fitted on that run's validation pixels
    (ensemble mean) is applied to every member's event probability, then
    threshold 0.5;
  - threshold: probabilities unchanged, decision threshold (and the
    region of interest of the uncertainty signals) set to the value at which
    the predicted burned area on validation equals the true area.

For each: per-chip F1 and failure labels are recomputed on all splits, the
uncertainty signals recomputed, the fusion refitted on train + val, and the
test chips scored. Failure rates differ between versions, so AURCs are
compared against each version's own random baseline. Bootstrap 95%
intervals are given for the original run.

Run on the cluster (CPU only):
  python -m scripts.evaluate_recalibrated_failures --outputs-root outputs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from scripts.evaluate_conformal_repeats import summarize
from scripts.evaluate_recalibration import area_matching_threshold, fit_recalibrators
from scripts.evaluate_repeats import bootstrap_intervals, model_caches
from scripts.evaluate_sen1floods11 import TAU, fuse_and_score, load_cache, model_signals

VARIANTS = ("uncalibrated", "platt", "isotonic", "threshold")
CHUNK = 16


def per_chip_f1(event_prob: np.ndarray, masks: np.ndarray, threshold: float) -> np.ndarray:
    """event_prob: (n, H, W) ensemble-mean event probability. NaN if a chip has
    no event pixels in the label and none predicted (as in the caches)."""
    valid = masks != -1
    pred = (event_prob >= threshold) & valid
    true = (masks == 1) & valid
    tp = (pred & true).sum(axis=(1, 2)).astype(float)
    fp = (pred & ~true).sum(axis=(1, 2)).astype(float)
    fn = (~pred & true).sum(axis=(1, 2)).astype(float)
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), np.nan)


def remap_members(probs: np.ndarray, fn) -> np.ndarray:
    """Apply a probability map to every member's event probability (last
    class); two-class background = 1 - event. Chunked over chips."""
    out = np.empty_like(probs)
    for start in range(0, probs.shape[1], CHUNK):
        event = fn(probs[:, start : start + CHUNK, -1].astype(np.float64))
        out[:, start : start + CHUNK, -1] = event
        out[:, start : start + CHUNK, 0] = 1.0 - event
    return out


def evaluate_run(splits: dict, variants=VARIANTS) -> dict:
    val = splits["val"]
    val_mean = val["probs"][:, :, -1].mean(axis=0)
    valid = val["mask"] != -1
    val_p, val_y = val_mean[valid].astype(np.float64), (val["mask"][valid] == 1).astype(float)
    recalibrators = fit_recalibrators(val_p, val_y)
    area_threshold = area_matching_threshold(val_p, val_y)
    del val_mean, val_p, val_y

    results = {"area_matching_threshold": area_threshold}
    for variant in variants:
        if variant in ("platt", "isotonic"):
            fn = recalibrators[variant][0]
            data = {s: {**d, "probs": remap_members(d["probs"], fn)} for s, d in splits.items()}
            threshold = 0.5
        else:
            data = splits
            threshold = area_threshold if variant == "threshold" else 0.5
        f1 = {s: per_chip_f1(d["probs"][:, :, -1].mean(axis=0), d["mask"], threshold) for s, d in data.items()}
        signals = model_signals(data["train"], data["val"], data["test"], roi_threshold=threshold)
        r = fuse_and_score(signals, f1, data["test"]["chip_id"], TAU, return_scores=True)
        scores = r.pop("scores")
        test_f1 = f1["test"][np.isfinite(f1["test"])]
        r["decision_threshold"] = threshold
        r["test_mean_chip_f1"] = float(np.mean(test_f1))
        r["test_failure_rate"] = float(np.mean(test_f1 < TAU))
        singles = [k for k in r if k.startswith("baseline_") and k != "baseline_random"]
        best = min(singles, key=lambda k: r[k]["aurc"])
        r["best_single_signal"] = best[len("baseline_"):]
        r["fused_minus_best_single"] = r["fused"]["aurc"] - r[best]["aurc"]
        r["fused_over_random"] = r["fused"]["aurc"] / r["baseline_random"]["aurc"]
        r["scores"] = scores
        results[variant] = r
        del data
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default="outputs")
    args = parser.parse_args()

    runs = model_caches(args.outputs_root)["burn_scars"]["ssl4eo"]
    per_seed = {}
    for seed, cache_dir in sorted(runs.items()):
        splits = {s: load_cache(os.path.join(cache_dir, f"{s}.npz")) for s in ("train", "val", "test")}
        per_seed[seed] = evaluate_run(splits)
        del splits
        for v in VARIANTS:
            r = per_seed[seed][v]
            print(
                f"seed {seed} {v:12s} thr={r['decision_threshold']:.2f} chipF1={r['test_mean_chip_f1']:.3f} "
                f"fail={r['test_failure_rate']:.3f} fused={r['fused']['aurc']:.3f} random={r['baseline_random']['aurc']:.3f} "
                f"best={r['best_single_signal']} {r['fused_minus_best_single']:+.3f} R@0.5={r['fused']['risk_at_0.5']:.3f}",
                flush=True,
            )

    results = {"seeds": sorted(per_seed)}
    for v in VARIANTS:
        rs = [per_seed[s][v] for s in per_seed]
        results[v] = {
            "fused_aurc": summarize([r["fused"]["aurc"] for r in rs]),
            "random_aurc": summarize([r["baseline_random"]["aurc"] for r in rs]),
            "fused_over_random": summarize([r["fused_over_random"] for r in rs]),
            "risk_at_0.5": summarize([r["fused"]["risk_at_0.5"] for r in rs]),
            "test_failure_rate": summarize([r["test_failure_rate"] for r in rs]),
            "test_mean_chip_f1": summarize([r["test_mean_chip_f1"] for r in rs]),
            "n_seeds_fused_beats_best_single": int(sum(r["fused_minus_best_single"] < 0 for r in rs)),
            "original_run_bootstrap": bootstrap_intervals(per_seed[0][v]["scores"]),
            "original_run_selected_features": per_seed[0][v]["selected_features"],
        }
    for s in per_seed:
        for v in VARIANTS:
            per_seed[s][v].pop("scores")
    results["per_seed"] = {str(s): r for s, r in per_seed.items()}

    output = os.path.join(args.outputs_root, "recalibrated_failures_evaluation.json")
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({v: {k: results[v][k] for k in ("fused_aurc", "random_aurc", "fused_over_random", "test_failure_rate", "n_seeds_fused_beats_best_single")} for v in VARIANTS}, indent=1))
    print("wrote", output)


if __name__ == "__main__":
    main()
