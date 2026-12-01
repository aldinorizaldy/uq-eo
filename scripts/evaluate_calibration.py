"""Are the per-pixel probabilities calibrated? (report §11)

For each model, on the test split: does a pixel predicted as "70% burned /
flooded" turn out to be burned / flooded about 70% of the time? Reported as
  - a reliability curve (10 equal-width bins of predicted event probability:
    mean predicted probability vs observed event frequency, pixel counts);
  - expected calibration error (ECE, pixel-weighted gap between the two) and
    the Brier score;
  - the same after temperature scaling: one scalar T fitted on the
    validation split by minimising log loss, applied to the ensemble-mean
    logit. Post-hoc, model-agnostic, preserves every pixel's ranking.
ECE over all pixels is dominated by easy background pixels, so it is also
reported over the "uncertain" pixels only (predicted probability between 0.1
and 0.9), where calibration actually matters for decisions.

Not runnable in this sandbox -- run on the cluster (CPU only):
  python -m scripts.evaluate_calibration --outputs-root outputs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

N_BINS = 10
N_FIT_PIXELS = 2_000_000
TEMPERATURE_GRID = np.exp(np.linspace(np.log(0.25), np.log(8.0), 61))
EPS = 1e-6
MODELS = {
    "burn_scars_ssl4eo": "burn_scars_cache",
    "sen1floods11_prithvi": "sen1floods11_cache_prithvi",
    "sen1floods11_unet": "sen1floods11_cache_unet",
}


def event_prob_and_labels(cache_path: str) -> tuple:
    """Ensemble-mean event probability and binary labels of all valid pixels."""
    with np.load(cache_path, allow_pickle=True) as data:
        event_prob = data["probs"][:, :, -1].mean(axis=0)
        masks = data["mask"]
    valid = masks != -1
    return event_prob[valid].astype(np.float64), (masks[valid] == 1).astype(np.float64)


def reliability(prob: np.ndarray, label: np.ndarray, n_bins: int = N_BINS) -> dict:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(prob, edges[1:-1], right=True), 0, n_bins - 1)
    counts = np.bincount(idx, minlength=n_bins).astype(float)
    sum_prob = np.bincount(idx, weights=prob, minlength=n_bins)
    sum_label = np.bincount(idx, weights=label, minlength=n_bins)
    nonempty = counts > 0
    mean_prob = np.where(nonempty, sum_prob / np.maximum(counts, 1), np.nan)
    freq = np.where(nonempty, sum_label / np.maximum(counts, 1), np.nan)
    gaps = np.abs(mean_prob - freq)
    ece = float(np.nansum(gaps * counts) / counts.sum()) if counts.sum() else float("nan")
    return {
        "bin_edges": edges.tolist(),
        "mean_predicted": [None if np.isnan(v) else float(v) for v in mean_prob],
        "observed_frequency": [None if np.isnan(v) else float(v) for v in freq],
        "pixel_count": counts.astype(int).tolist(),
        "ece": ece,
    }


def calibration_summary(prob: np.ndarray, label: np.ndarray) -> dict:
    uncertain = (prob >= 0.1) & (prob <= 0.9)
    curve = reliability(prob, label)
    return {
        "ece": curve["ece"],
        "ece_uncertain_pixels": reliability(prob[uncertain], label[uncertain])["ece"] if uncertain.any() else None,
        "fraction_uncertain_pixels": float(uncertain.mean()),
        "brier": float(np.mean((prob - label) ** 2)),
        "mean_predicted": float(prob.mean()),
        "observed_frequency": float(label.mean()),
        "reliability_curve": curve,
    }


def apply_temperature(prob: np.ndarray, temperature: float) -> np.ndarray:
    p = np.clip(prob, EPS, 1 - EPS)
    logit = np.log(p) - np.log1p(-p)
    return 1.0 / (1.0 + np.exp(-logit / temperature))


def fit_temperature(prob: np.ndarray, label: np.ndarray) -> float:
    """Temperature minimising mean log loss, by grid search (1-D, convex in practice)."""
    def log_loss(t):
        q = np.clip(apply_temperature(prob, t), EPS, 1 - EPS)
        return -np.mean(label * np.log(q) + (1 - label) * np.log1p(-q))

    losses = [log_loss(t) for t in TEMPERATURE_GRID]
    return float(TEMPERATURE_GRID[int(np.argmin(losses))])


def evaluate_model(val_prob, val_label, test_prob, test_label, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    if len(val_prob) > N_FIT_PIXELS:
        pick = rng.choice(len(val_prob), size=N_FIT_PIXELS, replace=False)
        val_prob, val_label = val_prob[pick], val_label[pick]
    temperature = fit_temperature(val_prob, val_label)
    return {
        "n_test_pixels": int(len(test_prob)),
        "uncalibrated": calibration_summary(test_prob, test_label),
        "temperature": temperature,
        "temperature_scaled": calibration_summary(apply_temperature(test_prob, temperature), test_label),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default="/outputs")
    args = parser.parse_args()

    results = {}
    for name, cache in MODELS.items():
        cache_dir = os.path.join(args.outputs_root, cache)
        val_prob, val_label = event_prob_and_labels(os.path.join(cache_dir, "val.npz"))
        test_prob, test_label = event_prob_and_labels(os.path.join(cache_dir, "test.npz"))
        results[name] = evaluate_model(val_prob, val_label, test_prob, test_label)
        del val_prob, val_label, test_prob, test_label
        r = results[name]
        print(
            f"{name}: ECE {r['uncalibrated']['ece']:.4f} -> {r['temperature_scaled']['ece']:.4f} "
            f"(T={r['temperature']:.2f}); uncertain-pixel ECE {r['uncalibrated']['ece_uncertain_pixels']:.4f} -> "
            f"{r['temperature_scaled']['ece_uncertain_pixels']:.4f}"
        )

    output = os.path.join(args.outputs_root, "calibration_evaluation.json")
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
