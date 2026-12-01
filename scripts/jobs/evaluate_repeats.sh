#!/bin/bash
# Across-seed summary + bootstrap CIs for failure prediction. Run after the seed
# replicate jobs. Request: gpus 0, cpus 4, mem 48G.
set -euo pipefail
source "$(dirname "$0")/_env.sh"
python3 -m scripts.evaluate_repeats --outputs-root outputs
