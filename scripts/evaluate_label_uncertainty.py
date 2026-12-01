"""How much does uncertainty in the reference labels matter? (report §11)

Every result so far treats the Sen1Floods11 hand labels as truth. Sen1Floods11
also ships an independent labelling of the same 446 chips: S1OtsuLabelHand,
flood masks from Otsu thresholding of Sentinel-1 radar backscatter. The two
differ for genuine reasons -- annotator judgement, radar blind spots
(flooded vegetation, urban areas), and up to a few days between the radar
and optical acquisitions -- so their disagreement is a lower bound on how
uncertain the "truth" itself is. Questions, for each flood model, on the
West African test chips:
  1. How much do the two labellings disagree?
  2. How much do the headline results change if the radar labels are the
     reference: pooled F1, which chips count as failures, failure-prediction
     AURC (fusion still fitted on hand labels), and conformal coverage
     (calibrated on hand labels)?
  3. Is the model's predictive uncertainty higher exactly where the two
     labellings disagree -- i.e. does it see the same ambiguity?
All comparisons use pixels valid in both labellings.

Not runnable in this sandbox -- run on the cluster (CPU only), after
downloading the S1OtsuLabelHand layer (scripts/jobs/download_s1otsu_labels.sh):
  python -m scripts.evaluate_label_uncertainty --outputs-root outputs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import rasterio

from eouq.layers.l3_guarantee import split_conformal_threshold
from scripts.diagnose_sen1floods11_f1 import f1_from_counts, pixel_counts
from scripts.evaluate_burn_scars_conformal import ALPHA_COVERAGE, N_PIXELS_PER_CHIP, sample_pixel_nonconformity
from scripts.evaluate_sen1floods11 import TAU, load_cache, run_evaluation
from scripts.extract_burn_scars_cache import per_chip_f1

N_AUROC_PIXELS = 2_000_000
N_SPLITS = 20


def load_alternative_labels(root: str, chip_ids) -> np.ndarray:
    """S1 Otsu labels as {-1 invalid, 0 dry, 1 water}, same grid as the hand labels."""
    labels = []
    for chip_id in chip_ids:
        with rasterio.open(os.path.join(root, "S1OtsuLabelHand", f"{chip_id}_S1OtsuLabelHand.tif")) as src:
            raw = src.read(1)
        labels.append(np.where(np.isin(raw, (0, 1)), raw, -1).astype(np.int64))
    return np.stack(labels)


def restrict_to_common_valid(hand: np.ndarray, alt: np.ndarray) -> tuple:
    """Mark pixels invalid in either labelling as -1 in both."""
    invalid = (hand == -1) | (alt == -1)
    return np.where(invalid, -1, hand), np.where(invalid, -1, alt)


def label_agreement(hand: np.ndarray, alt: np.ndarray) -> dict:
    valid = hand != -1
    h, a = hand[valid] == 1, alt[valid] == 1
    agreement = float(np.mean(h == a))
    p_yes = h.mean() * a.mean() + (1 - h.mean()) * (1 - a.mean())
    tp, fp, fn = np.sum(h & a), np.sum(~h & a), np.sum(h & ~a)
    per_chip_disagreement = np.array(
        [np.mean(hand[i][hand[i] != -1] != alt[i][hand[i] != -1]) if (hand[i] != -1).any() else np.nan for i in range(len(hand))]
    )
    return {
        "n_valid_pixels": int(valid.sum()),
        "pixel_agreement": agreement,
        "cohens_kappa": float((agreement - p_yes) / (1 - p_yes)) if p_yes < 1 else float("nan"),
        "f1_radar_vs_hand": f1_from_counts(tp, fp, fn),
        "water_fraction_hand": float(h.mean()),
        "water_fraction_radar": float(a.mean()),
        "fraction_chips_over_5pct_disagreement": float(np.nanmean(per_chip_disagreement > 0.05)),
    }


def pooled_f1(event_prob: np.ndarray, labels: np.ndarray) -> float:
    tp, fp, fn, _, _ = pixel_counts(event_prob, labels)
    return f1_from_counts(tp.sum(), fp.sum(), fn.sum())


def binary_auroc(scores: np.ndarray, positives: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if positives.all() or not positives.any():
        return float("nan")
    return float(roc_auc_score(positives, scores))


def disagreement_vs_uncertainty(mean_probs: np.ndarray, hand: np.ndarray, alt: np.ndarray, seed: int = 0) -> dict:
    """Is predictive entropy higher where the labellings disagree?"""
    p = np.clip(mean_probs[:, -1], 1e-6, 1 - 1e-6)
    entropy = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    valid = hand != -1
    ent, disagree = entropy[valid], (hand != alt)[valid]
    rng = np.random.default_rng(seed)
    if ent.size > N_AUROC_PIXELS:
        pick = rng.choice(ent.size, size=N_AUROC_PIXELS, replace=False)
        ent, disagree = ent[pick], disagree[pick]
    return {
        "fraction_disagreement_pixels": float(disagree.mean()),
        "mean_entropy_where_labels_agree": float(ent[~disagree].mean()),
        "mean_entropy_where_labels_disagree": float(ent[disagree].mean()) if disagree.any() else None,
        "auroc_entropy_detects_disagreement": binary_auroc(ent, disagree),
    }


def coverage_under_alternative_labels(test: dict, alt: np.ndarray, n_splits: int = N_SPLITS) -> dict:
    """Split conformal calibrated on hand labels; coverage measured against hand
    vs radar labels on the other half, over repeated random splits."""
    mean_probs = test["probs"].mean(axis=0)
    hand_cov, alt_cov = [], []
    n = len(test["mask"])
    for seed in range(n_splits):
        order = np.random.default_rng(seed).permutation(n)
        calib, eval_ = order[: n // 2], order[n // 2 :]
        calib_scores, _ = sample_pixel_nonconformity(mean_probs[calib], test["mask"][calib], N_PIXELS_PER_CHIP, seed)
        threshold = split_conformal_threshold(calib_scores, ALPHA_COVERAGE)
        # Same sampled pixels for both references: sample once from pixels valid in both.
        hand_scores, _ = sample_pixel_nonconformity(mean_probs[eval_], test["mask"][eval_], N_PIXELS_PER_CHIP, seed + 1)
        alt_scores, _ = sample_pixel_nonconformity(mean_probs[eval_], alt[eval_], N_PIXELS_PER_CHIP, seed + 1)
        hand_cov.append(float(np.mean(hand_scores <= threshold)))
        alt_cov.append(float(np.mean(alt_scores <= threshold)))
    return {
        "target": 1 - ALPHA_COVERAGE,
        "n_splits": n_splits,
        "coverage_vs_hand_labels": float(np.mean(hand_cov)),
        "coverage_vs_radar_labels": float(np.mean(alt_cov)),
    }


def evaluate_model(train: dict, val: dict, test: dict, alt_test: np.ndarray) -> dict:
    hand, alt = restrict_to_common_valid(test["mask"], alt_test)
    mean_probs = test["probs"].mean(axis=0)
    event_prob = mean_probs[:, -1]

    f1_hand, f1_alt = per_chip_f1(mean_probs, hand), per_chip_f1(mean_probs, alt)
    both = ~np.isnan(f1_hand) & ~np.isnan(f1_alt)
    fail_hand, fail_alt = f1_hand[both] < TAU, f1_alt[both] < TAU

    eval_ids = {str(c) for c, ok in zip(test["chip_id"], both) if ok}
    with_hand = run_evaluation(train, val, {**test, "mask": hand, "f1": f1_hand}, eval_chip_ids=eval_ids)
    with_alt = run_evaluation(train, val, {**test, "mask": alt, "f1": f1_alt}, eval_chip_ids=eval_ids)

    def headline(r):
        keys = ["fused"] + [k for k in r if k.startswith("baseline_")]
        return {k: {"aurc": r[k]["aurc"], "risk_at_0.5": r[k]["risk_at_0.5"]} for k in keys}

    return {
        "n_chips": int(both.sum()),
        "pooled_f1_vs_hand": pooled_f1(event_prob, hand),
        "pooled_f1_vs_radar": pooled_f1(event_prob, alt),
        "failure_rate_vs_hand": float(fail_hand.mean()),
        "failure_rate_vs_radar": float(fail_alt.mean()),
        "chips_changing_failure_status": int(np.sum(fail_hand != fail_alt)),
        "failure_prediction_vs_hand": headline(with_hand),
        "failure_prediction_vs_radar": headline(with_alt),
        "uncertainty_at_label_disagreement": disagreement_vs_uncertainty(mean_probs, hand, alt),
        "conformal": coverage_under_alternative_labels({**test, "mask": hand}, alt),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default="/outputs")
    parser.add_argument("--data-root", default="/data/sen1floods11")
    args = parser.parse_args()

    results = {}
    for model in ("prithvi", "unet"):
        cache_dir = os.path.join(args.outputs_root, f"sen1floods11_cache_{model}")
        train, val, test = (load_cache(os.path.join(cache_dir, f"{s}.npz")) for s in ("train", "val", "test"))
        alt_test = load_alternative_labels(args.data_root, test["chip_id"])
        if "label_agreement" not in results:
            results["label_agreement"] = label_agreement(*restrict_to_common_valid(test["mask"], alt_test))
            print(json.dumps(results["label_agreement"], indent=2))
        results[model] = evaluate_model(train, val, test, alt_test)
        del train, val, test
        print(json.dumps(results[model], indent=2))

    output = os.path.join(args.outputs_root, "label_uncertainty_evaluation.json")
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
