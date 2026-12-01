#!/bin/bash
# CPU analysis on the existing seed-0 caches. Request: gpus 0, cpus 4, mem 48G.
set -euo pipefail
source "$(dirname "$0")/_env.sh"
python3 -m scripts.evaluate_conformal_repeats --outputs-root outputs
