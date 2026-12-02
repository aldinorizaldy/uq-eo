#!/bin/bash
# Compact print of outputs/covariates_evaluation.json key numbers.
set -eu
source "$(dirname "$0")/_env.sh"
python3 - <<'PY'
import json
r = json.load(open("outputs/covariates_evaluation.json"))
print("covariates:", len(r["covariate_names"]), r["covariate_names"])
for k in ["burn_scars", "sen1floods11_prithvi", "sen1floods11_unet"]:
    fp = r[k]["failure_prediction"]
    print(f"\n== {k}  n_test={fp['model']['n_test_chips']}  random={fp['model']['baseline_random']['aurc']:.3f}")
    for s in ["model", "model+ui_summary", "model+ui_all", "ui_only", "model+ui_joint", "ui_joint_only"]:
        print(f"  {s:18s} fused AURC={fp[s]['fused']['aurc']:.3f} R@0.5={fp[s]['fused']['risk_at_0.5']:.3f} sel={fp[s]['selected_features']}")
    for s, d in fp["aurc_change_vs_model_signals"].items():
        print(f"  delta {s:18s} {d['point']:+.3f} CI[{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]")
    ui = {n[9:]: v["aurc"] for n, v in fp["model+ui_all"].items() if n.startswith("baseline_ui_")}
    best = sorted(ui.items(), key=lambda x: x[1])[:4]
    print("  best single U_I:", [(n, round(v, 3)) for n, v in best])
    print("  shift AUROC test vs val:", {a: round(b, 3) for a, b in fp.get("shift_detection_auroc_test_vs_val", {}).items()}, "joint by split:", {a: round(b, 2) for a, b in fp.get("joint_rarity_by_split", {}).items()})
    print("  mean extremity:", {a: round(b, 3) for a, b in fp["mean_extremity_by_split"].items()}, "rarity:", {a: round(b, 2) for a, b in fp["spatial_rarity_by_split"].items()})
    if "across_seeds" in r[k]:
        a = r[k]["across_seeds"]
        print("  SEEDS", a["seeds"])
        for s in ["model", "model+ui_summary", "model+ui_all", "ui_only", "model+ui_joint", "ui_joint_only"]:
            print(f"    {s:18s} mean={a[s]['mean']:.3f} sd={a[s]['std']:.3f} [{a[s]['p05']:.3f},{a[s]['p95']:.3f}]")
        print("    beats model:", {x: a[x] for x in a if x.startswith("n_seeds")})
    if "shift_guarantee" in r[k]:
        g = r[k]["shift_guarantee"]
        print("  separability:", {a: round(b, 3) for a, b in g["separability_auroc"].items()})
        for m in ["unweighted", "model_outputs", "covariates", "both", "covariates_shuffled_weights", "both_shuffled_weights"]:
            x = g[m]
            print(f"   {m:28s} FNR={x['fnr']['mean']:.3f}±{x['fnr']['std']:.3f} meet={x['fraction_splits_meeting_target']:.2f} "
                  f"FAR={x['false_alarm_rate']['mean']:.4f} area={x['area_ratio']['mean']:.2f} lam={x['lambda']['mean']:.2f} "
                  f"floor={x['fraction_at_lowest_threshold']:.2f} ESS={x['ess']['mean']:.1f}")
PY
