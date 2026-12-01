"""How robust are the headline failure-prediction results (report §7, §10)?

Two independent sources of variability:
  1. Training seed: the same evaluation (signals -> fusion -> AURC etc.) is
     repeated on every available seed replicate of each ensemble
     (scripts/train_seed_replicate.py), reported as mean, standard deviation
     and range across seeds. Prithvi is a fixed checkpoint (one "seed").
  2. Test-set sampling: for the original run (seed 0) of each model, a
     bootstrap over test chips gives 95% confidence intervals on the AURC of
     the fused score and each single signal, and on the paired differences
     "fused minus best single signal" and "fused minus random". The AURC of a
     random ordering is, in expectation, the failure rate itself, which is
     used as the random reference inside each resample.

Every model and seed of a task is scored on the same test chips (those with a
defined F1 in every cache of that task).

Not runnable in this sandbox -- run on the cluster (CPU only):
  python -m scripts.evaluate_repeats --outputs-root outputs
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

from eouq.metrics.selective_risk import aurc, risk_coverage_curve
from scripts.evaluate_conformal_repeats import summarize
from scripts.evaluate_sen1floods11 import TAU, common_valid_test_chips, load_cache, run_evaluation

N_BOOTSTRAP = 2000
METRICS = ("aurc", "risk_at_0.5", "risk_at_0.75", "audp")


def model_caches(outputs_root: str) -> dict:
    """{task: {model: {seed: cache_dir}}} for every cache present on disk."""
    def seeds(task: str) -> dict:
        found = {}
        for path in glob.glob(os.path.join(outputs_root, "seeds", f"{task}_seed*", "cache", "test.npz")):
            seed = int(re.search(r"_seed(\d+)", path).group(1))
            found[seed] = os.path.dirname(path)
        return found

    return {
        "burn_scars": {"ssl4eo": {0: os.path.join(outputs_root, "burn_scars_cache"), **seeds("burn_scars")}},
        "sen1floods11": {
            "prithvi": {0: os.path.join(outputs_root, "sen1floods11_cache_prithvi")},
            "unet": {0: os.path.join(outputs_root, "sen1floods11_cache_unet"), **seeds("sen1floods11")},
        },
    }


def selective_aurc(scores: np.ndarray, f1: np.ndarray, tau: float = TAU) -> float:
    coverage, risk = risk_coverage_curve(scores, (f1 < tau).astype(float))
    return aurc(coverage, risk)


def bootstrap_intervals(scores: dict, tau: float = TAU, n_bootstrap: int = N_BOOTSTRAP, seed: int = 0) -> dict:
    """scores: {"f1": (n,), "fused": (n,), <signal>: (n,), ...}. 95% percentile intervals."""
    f1 = scores["f1"]
    signals = [k for k in scores if k != "f1"]
    singles = [k for k in signals if k != "fused"]
    point = {k: selective_aurc(scores[k], f1, tau) for k in signals}
    best_single = min(singles, key=lambda k: point[k]) if singles else None

    rng = np.random.default_rng(seed)
    n = len(f1)
    draws = {k: [] for k in signals}
    diff_best, diff_random = [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        failure_rate = float(np.mean(f1[idx] < tau))
        values = {k: selective_aurc(scores[k][idx], f1[idx], tau) for k in signals}
        for k in signals:
            draws[k].append(values[k])
        diff_random.append(values["fused"] - failure_rate)
        if best_single:
            diff_best.append(values["fused"] - values[best_single])

    def interval(values):
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]

    result = {
        "n_chips": int(n),
        "failure_rate": float(np.mean(f1 < tau)),
        "aurc": {k: {"point": point[k], "ci95": interval(draws[k])} for k in signals},
        "fused_minus_random": {"point": point["fused"] - float(np.mean(f1 < tau)), "ci95": interval(diff_random)},
    }
    if best_single:
        result["best_single_signal"] = best_single
        result["fused_minus_best_single"] = {"point": point["fused"] - point[best_single], "ci95": interval(diff_best)}
    return result


def across_seeds(per_seed: dict) -> dict:
    """per_seed: {seed: run_evaluation result}. Mean/std/range of each metric."""
    keys = [k for k in next(iter(per_seed.values())) if k == "fused" or k.startswith("baseline_")]
    summary = {key: {m: summarize([r[key][m] for r in per_seed.values()]) for m in METRICS} for key in keys}
    fused_wins = 0
    for r in per_seed.values():
        best_single = min(r[k]["aurc"] for k in keys if k.startswith("baseline_") and k != "baseline_random")
        fused_wins += int(r["fused"]["aurc"] < best_single)
    summary["n_seeds"] = len(per_seed)
    summary["seeds"] = sorted(per_seed)
    summary["n_seeds_fused_beats_best_single"] = fused_wins
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default="/outputs")
    parser.add_argument("--n-bootstrap", type=int, default=N_BOOTSTRAP)
    args = parser.parse_args()

    results = {}
    for task, models in model_caches(args.outputs_root).items():
        common = common_valid_test_chips([d for seeds in models.values() for d in seeds.values()])
        print(f"{task}: scoring on {len(common)} test chips common to every model and seed")
        results[task] = {"n_common_test_chips": len(common)}
        for model, seeds in models.items():
            per_seed = {}
            for seed, cache_dir in sorted(seeds.items()):
                splits = {s: load_cache(os.path.join(cache_dir, f"{s}.npz")) for s in ("train", "val", "test")}
                result = run_evaluation(splits["train"], splits["val"], splits["test"], eval_chip_ids=common, return_scores=True)
                del splits
                scores = result.pop("scores")
                if seed == 0:
                    results[task].setdefault(model, {})["bootstrap_seed0"] = bootstrap_intervals(scores, n_bootstrap=args.n_bootstrap)
                per_seed[seed] = result
                print(f"  {model} seed {seed}: fused AURC {result['fused']['aurc']:.3f}")
            results[task][model]["across_seeds"] = across_seeds(per_seed)

    output = os.path.join(args.outputs_root, "repeats_evaluation.json")
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
