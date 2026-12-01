#!/bin/bash
# Fetch the S1OtsuLabelHand layer (independent radar-derived flood labels for the
# same 446 hand-labelled chips, a few MB) into data/sen1floods11/. Needs internet
# on the compute node. Request: gpus 0, cpus 1, mem 2G, 00:15:00.
set -euo pipefail
source "$(dirname "$0")/_env.sh"
python3 scripts/download_sen1floods11.py --output-dir data/sen1floods11 --layers S1OtsuLabelHand
ls data/sen1floods11/S1OtsuLabelHand | wc -l
