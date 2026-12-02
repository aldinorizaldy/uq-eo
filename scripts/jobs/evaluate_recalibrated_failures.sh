#!/bin/bash
# Failure prediction for the recalibrated burn-scar model (original run + seeds). CPU only.
set -eu
source "$(dirname "$0")/_env.sh"
python3 -m scripts.evaluate_recalibrated_failures --outputs-root outputs
