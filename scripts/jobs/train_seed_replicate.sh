#!/bin/bash
# Seed replicate: retrain one task's ensemble with a new seed and extract its cache.
# args: <burn_scars|sen1floods11> <seed >= 1>. Request: gpus 1, cpus 8, mem 48G, ~1h.
set -euo pipefail
TASK="${1:?usage: train_seed_replicate.sh <task> <seed>}"
SEED="${2:?usage: train_seed_replicate.sh <task> <seed>}"
source "$(dirname "$0")/_env.sh"
python3 -m scripts.train_seed_replicate --task "$TASK" --seed "$SEED"
