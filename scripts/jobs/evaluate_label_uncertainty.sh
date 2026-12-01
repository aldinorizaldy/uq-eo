#!/bin/bash
# Hand vs radar-derived flood labels. Needs data/sen1floods11/S1OtsuLabelHand.
# Request: gpus 0, cpus 4, mem 48G.
set -euo pipefail
source "$(dirname "$0")/_env.sh"
python3 -m scripts.evaluate_label_uncertainty --outputs-root outputs --data-root data/sen1floods11
