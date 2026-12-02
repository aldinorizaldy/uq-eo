#!/bin/bash
# Print summary statistics of the extracted covariate tables.
set -eu
source "$(dirname "$0")/_env.sh"
python3 - <<'PY'
import numpy as np
for ds in ["burn_scars", "sen1floods11"]:
    d = np.load(f"outputs/covariates/{ds}.npz")
    X, names = d["covariates"], [str(n) for n in d["feature_names"]]
    print(f"== {ds} {X.shape}; chips with all-zero terrain: {int((np.abs(X[:, :6]).sum(1) == 0).sum())}")
    for j, n in enumerate(names):
        col = X[:, j]
        print(f"  {n:16s} nan={int(np.isnan(col).sum()):3d} min={np.nanmin(col):9.2f} med={np.nanmedian(col):9.2f} max={np.nanmax(col):9.2f}")
    for i in range(0, len(X), max(1, len(X) // 6)):
        print("  ", d["chip_id"][i], np.round(d["coords"][i], 2), np.round(X[i, :6], 1))
PY
