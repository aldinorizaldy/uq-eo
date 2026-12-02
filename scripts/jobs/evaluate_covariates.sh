#!/bin/bash
# U_I covariate signal: failure prediction with/without U_I, and covariate-
# weighted flood FNR guarantee under shift. CPU only.
set -eu
source "$(dirname "$0")/_env.sh"
python3 -m scripts.evaluate_covariates --outputs-root outputs "$@"
