"""Treating the reference labels as uncertain (report §12.4, §14).

§12.4 showed that the two available Sen1Floods11 labellings (hand-drawn and
Sentinel-1 radar/Otsu) disagree substantially, and that a failure predictor
trained on hand-label failures can collapse when failures are defined by the
radar labels. Here a third reference is added -- a **consensus** that keeps
only pixels on which both labellings agree and marks the rest ambiguous
(excluded) -- and the failure predictor is trained on failures defined by
each reference (train + val chips) and evaluated against each reference
(test chips): a 3 x 3 transfer matrix per model.

The uncertainty signals are label-free and identical throughout; only the
failure labels (per-chip F1 < 0.6 against the given reference) change.
Every cell is scored on the same test chips (those with a defined F1 under
all three references) and compared with its own random baseline.

Run on the cluster (CPU only):
  python -m scripts.evaluate_reference_choice --outputs-root outputs
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from scripts.evaluate_conformal_repeats import summarize
from scripts.evaluate_covariates import paired_bootstrap
from scripts.evaluate_label_uncertainty import load_alternative_labels, restrict_to_common_valid
from scripts.evaluate_recalibrated_failures import per_chip_f1
from scripts.evaluate_repeats import model_caches
from scripts.evaluate_sen1floods11 import TAU, fuse_and_score, load_cache, model_signals

REFERENCES = ("hand", "radar", "consensus")


def references(hand_mask: np.ndarray, radar_mask: np.ndarray) -> dict:
    hand, radar = restrict_to_common_valid(hand_mask, radar_mask)
    consensus = np.where(hand == radar, hand, -1)
    return {"hand": hand, "radar": radar, "consensus": consensus}


def pooled_f1(event_prob: np.ndarray, mask: np.ndarray) -> float:
    valid = mask != -1
    pred, true = (event_prob >= 0.5) & valid, (mask == 1) & valid
    tp = (pred & true).sum()
    return float(2 * tp / max(1, pred.sum() + true.sum()))


def transfer_matrix(splits: dict, radar: dict) -> dict:
    refs = {s: references(splits[s]["mask"], radar[s]) for s in splits}
    event = {s: splits[s]["probs"][:, :, -1].mean(axis=0) for s in splits}
    f1 = {r: {s: per_chip_f1(event[s], refs[s][r], 0.5) for s in splits} for r in REFERENCES}
    defined = np.all([np.isfinite(f1[r]["test"]) for r in REFERENCES], axis=0)
    eval_ids = {str(c) for c, ok in zip(splits["test"]["chip_id"], defined) if ok}

    test_refs = refs["test"]
    out = {
        "n_test_chips": int(defined.sum()),
        "share_valid_pixels_ambiguous": float(np.mean(test_refs["consensus"][test_refs["hand"] != -1] == -1)),
        "pooled_f1": {r: pooled_f1(event["test"], test_refs[r]) for r in REFERENCES},
        "failure_rate": {r: float(np.mean(f1[r]["test"][defined] < TAU)) for r in REFERENCES},
        "failure_rate_train_val": {r: float(np.nanmean(np.r_[f1[r]["train"], f1[r]["val"]] < TAU)) for r in REFERENCES},
    }
    signals = model_signals(splits["train"], splits["val"], splits["test"])
    matrix, scores = {}, {}
    for train_ref in REFERENCES:
        for test_ref in REFERENCES:
            labels = {"train": f1[train_ref]["train"], "val": f1[train_ref]["val"], "test": f1[test_ref]["test"]}
            r = fuse_and_score(signals, labels, splits["test"]["chip_id"], TAU, eval_chip_ids=eval_ids, return_scores=True)
            scores[(train_ref, test_ref)] = r.pop("scores")
            singles = {k[len("baseline_"):]: v["aurc"] for k, v in r.items() if k.startswith("baseline_") and k != "baseline_random"}
            matrix[f"train_{train_ref}|test_{test_ref}"] = {
                "fused_aurc": r["fused"]["aurc"],
                "random_aurc": r["baseline_random"]["aurc"],
                "fused_over_random": r["fused"]["aurc"] / r["baseline_random"]["aurc"],
                "entropy_aurc": singles.get("roi_entropy"),
                "best_single": min(singles, key=singles.get),
                "best_single_aurc": min(singles.values()),
                "selected_features": r["selected_features"],
            }
    out["transfer"] = matrix
    # Paired bootstrap: does training on another reference beat training on
    # hand labels, scored against the same test reference on the same chips?
    out["vs_training_on_hand"] = {
        f"train_{alt}|test_{test_ref}": paired_bootstrap(
            scores[("hand", test_ref)]["f1"], scores[("hand", test_ref)]["fused"], scores[(alt, test_ref)]["fused"]
        )
        for alt in ("consensus", "radar")
        for test_ref in REFERENCES
    }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--data-root", default="data/sen1floods11")
    args = parser.parse_args()

    def run(cache_dir):
        splits = {s: load_cache(os.path.join(cache_dir, f"{s}.npz")) for s in ("train", "val", "test")}
        radar = {s: load_alternative_labels(args.data_root, [str(c) for c in splits[s]["chip_id"]]) for s in splits}
        return transfer_matrix(splits, radar)

    results = {}
    for model in ("prithvi", "unet"):
        results[model] = run(os.path.join(args.outputs_root, f"sen1floods11_cache_{model}"))
        r = results[model]
        print(model, "n", r["n_test_chips"], "ambiguous", round(r["share_valid_pixels_ambiguous"], 3), "F1", r["pooled_f1"], "fail", r["failure_rate"])
        for key, m in r["transfer"].items():
            print(f"  {key:32s} fused={m['fused_aurc']:.3f} random={m['random_aurc']:.3f} ratio={m['fused_over_random']:.2f} "
                  f"entropy={m['entropy_aurc']:.3f} best={m['best_single']}:{m['best_single_aurc']:.3f}")
        for key, b in r["vs_training_on_hand"].items():
            print(f"  delta {key:28s} {b['point']:+.3f} CI[{b['ci95'][0]:+.3f},{b['ci95'][1]:+.3f}]")

    # U-Net training-seed replicates, if their caches exist.
    seeds = model_caches(args.outputs_root)["sen1floods11"]["unet"]
    if len(seeds) > 1:
        per_seed = {0: results["unet"]}
        for seed, cache_dir in sorted(seeds.items()):
            if seed:
                per_seed[seed] = run(cache_dir)
        summary = {"seeds": sorted(per_seed)}
        for key in results["unet"]["transfer"]:
            summary[key] = summarize([r["transfer"][key]["fused_over_random"] for r in per_seed.values()])
        for alt in ("consensus", "radar"):
            for test_ref in REFERENCES:
                summary[f"n_seeds_train_{alt}_beats_hand|test_{test_ref}"] = int(sum(
                    r["transfer"][f"train_{alt}|test_{test_ref}"]["fused_aurc"] < r["transfer"][f"train_hand|test_{test_ref}"]["fused_aurc"]
                    for r in per_seed.values()
                ))
        results["unet_across_seeds"] = summary
        print(json.dumps(summary, indent=1))

    output = os.path.join(args.outputs_root, "reference_choice_evaluation.json")
    with open(output, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", output)


if __name__ == "__main__":
    main()
