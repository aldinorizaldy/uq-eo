"""Stability and spatial validity of the conformal results (report §9, §11).

Two questions, both on the original seed-0 caches:
  1. Repeated splits: how much do the conformal results vary across random
     calibration/evaluation splits? Each analysis is re-run N_SPLITS times
     and summarised by mean, standard deviation and 5-95% range.
  2. Spatial blocking: neighbouring chips are correlated, which violates the
     exchangeability that conformal guarantees assume. Random chip-level
     splits put neighbours on both sides, which can flatter coverage. Here
     whole spatial blocks (grid cells) are assigned to calibration or
     evaluation instead, and the results are compared with random splits.

Burn scars: report §9 + §11.1-11.2 analyses (2-degree blocks, matching the
L4 districts). Floods: the §11.3 geographic-shift analysis per model, with
the in-region calibration half drawn either by chip or by 0.5-degree block.

Not runnable in this sandbox -- run on the cluster (CPU only):
  python -m scripts.evaluate_conformal_repeats --outputs-root outputs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from scripts.evaluate_burn_scars_conformal import grid_district_labels, load_cache, run_conformal_evaluation
from scripts.evaluate_sen1floods11_conformal import run_shift_evaluation

N_SPLITS = 50
BURN_BLOCK_DEG = 2.0
FLOOD_BLOCK_DEG = 0.5


def blocked_half_split(block_labels: np.ndarray, seed: int) -> tuple:
    """Assign whole blocks, in random order, to calibration until it holds about
    half the chips; the rest is evaluation. Returns (calib_idx, eval_idx)."""
    rng = np.random.default_rng(seed)
    blocks = np.unique(block_labels)
    rng.shuffle(blocks)
    target = len(block_labels) / 2
    calib_blocks, n_calib = [], 0
    for block in blocks:
        if n_calib >= target:
            break
        calib_blocks.append(block)
        n_calib += int(np.sum(block_labels == block))
    in_calib = np.isin(block_labels, calib_blocks)
    if in_calib.all() or not in_calib.any():
        raise ValueError("need at least two spatial blocks for a blocked split")
    return np.where(in_calib)[0], np.where(~in_calib)[0]


def summarize(values: list) -> dict:
    arr = np.array([v for v in values if v is not None and not np.isnan(v)], dtype=float)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "p05": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
    }


def burn_metrics(result: dict) -> dict:
    l4 = result["l4_aggregation"]
    metrics = {
        "split_coverage": result["split_conformal"]["coverage"]["overall"],
        "split_disparity": result["split_conformal"]["coverage_disparity"],
        "mondrian_disparity": result["mondrian_conformal"]["coverage_disparity"],
        "fusion_disparity": result["conformal_fusion"]["coverage_disparity"],
        "risk_control_fnr": result["conformal_risk_control"]["mean_fnr_on_eval"],
        "risk_control_fnr_within_target": float(
            result["conformal_risk_control"]["mean_fnr_on_eval"] <= result["conformal_risk_control"]["alpha_fnr_target"]
        ),
        "district_coverage": l4["district_conformal_coverage"],
        "bootstrap_contains_true_total": float(l4["grand_total_true_inside_bootstrap_interval"]),
        "predicted_to_true_total": l4["grand_total_predicted_pixels"] / l4["grand_total_true_pixels"],
    }
    if "localized_conformal" in result:
        metrics["localized_disparity"] = result["localized_conformal"]["coverage_disparity"]
    return metrics


def flood_metrics(result: dict) -> dict:
    crc = result["conformal_risk_control"]
    metrics = {}
    for where in ("calibrated_on_other_continents", "calibrated_in_distribution"):
        short = "elsewhere" if where.endswith("continents") else "in_region"
        metrics[f"coverage_{short}"] = result[where]["coverage"]["overall"]
        fnr = crc[where]["mean_fnr_on_eval"]
        metrics[f"fnr_{short}"] = fnr
        metrics[f"fnr_{short}_within_target"] = float(fnr <= crc["alpha_fnr_target"])
    weighted = crc["calibrated_elsewhere_weighted"]
    metrics["fnr_elsewhere_weighted"] = weighted["mean_fnr_on_eval"]
    metrics["fnr_elsewhere_weighted_within_target"] = float(weighted["mean_fnr_on_eval"] <= crc["alpha_fnr_target"])
    metrics["effective_calibration_chips_weighted"] = weighted["effective_calibration_chips"]
    return metrics


def repeat(run_one, metric_fn, n_splits: int) -> dict:
    """Run `run_one(seed)` for each seed. A blocked split can leave a region with
    no calibration chips (Mondrian conformal then has no threshold for it); such
    splits are skipped and counted rather than aborting the whole analysis."""
    per_split, n_skipped = [], 0
    for seed in range(n_splits):
        try:
            per_split.append(metric_fn(run_one(seed)))
        except (KeyError, ValueError) as err:
            n_skipped += 1
            print(f"  split {seed} skipped: {err!r}")
    summary = {key: summarize([m.get(key) for m in per_split]) for key in per_split[0]} if per_split else {}
    summary["n_skipped_splits"] = n_skipped
    return summary


def run_burn_scars(test: dict, n_splits: int) -> dict:
    blocks = grid_district_labels(test["coords"], BURN_BLOCK_DEG)
    return {
        "n_blocks": int(len(np.unique(blocks))),
        "block_deg": BURN_BLOCK_DEG,
        "random_split": repeat(lambda s: run_conformal_evaluation(test, seed=s), burn_metrics, n_splits),
        "blocked_split": repeat(
            lambda s: run_conformal_evaluation(test, seed=s, split=blocked_half_split(blocks, s)), burn_metrics, n_splits
        ),
    }


def run_sen1floods11(val: dict, test: dict, n_splits: int) -> dict:
    blocks = grid_district_labels(test["coords"], FLOOD_BLOCK_DEG)
    return {
        "n_blocks": int(len(np.unique(blocks))),
        "block_deg": FLOOD_BLOCK_DEG,
        "random_split": repeat(lambda s: run_shift_evaluation(val, test, seed=s), flood_metrics, n_splits),
        "blocked_split": repeat(
            lambda s: run_shift_evaluation(val, test, seed=s, in_region_split=blocked_half_split(blocks, s)),
            flood_metrics,
            n_splits,
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default="/outputs")
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    args = parser.parse_args()

    results = {"n_splits": args.n_splits}
    test = load_cache(os.path.join(args.outputs_root, "burn_scars_cache", "test.npz"))
    results["burn_scars"] = run_burn_scars(test, args.n_splits)
    del test
    print(json.dumps(results["burn_scars"], indent=2))

    for model in ("prithvi", "unet"):
        cache_dir = os.path.join(args.outputs_root, f"sen1floods11_cache_{model}")
        val, test = load_cache(os.path.join(cache_dir, "val.npz")), load_cache(os.path.join(cache_dir, "test.npz"))
        results[f"sen1floods11_{model}"] = run_sen1floods11(val, test, args.n_splits)
        del val, test
        print(json.dumps(results[f"sen1floods11_{model}"], indent=2))

    output = os.path.join(args.outputs_root, "conformal_repeats_evaluation.json")
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
