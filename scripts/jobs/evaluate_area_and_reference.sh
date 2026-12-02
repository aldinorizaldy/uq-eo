#!/bin/bash
# Per-chip flooded-area intervals under shift, and reference-choice transfer. CPU only.
set -eu
source "$(dirname "$0")/_env.sh"
python3 -m scripts.evaluate_area_intervals --outputs-root outputs
python3 -m scripts.evaluate_reference_choice --outputs-root outputs
