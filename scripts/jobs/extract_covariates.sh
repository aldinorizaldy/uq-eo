#!/bin/bash
# Per-chip covariates (terrain from Copernicus DEM GLO-30, read remotely;
# optionally HydroATLAS) for both datasets. Usage:
#   extract_covariates.sh [path/to/BasinATLAS_v10.gdb]
set -eu
source "$(dirname "$0")/_env.sh"
HYDRO_ARGS=()
if [ $# -ge 1 ]; then HYDRO_ARGS=(--hydroatlas "$1"); fi
python3 -m scripts.extract_covariates --dataset burn_scars --root data/burn_scars \
    --output outputs/covariates/burn_scars.npz "${HYDRO_ARGS[@]}"
python3 -m scripts.extract_covariates --dataset sen1floods11 --root data/sen1floods11 \
    --output outputs/covariates/sen1floods11.npz "${HYDRO_ARGS[@]}"
