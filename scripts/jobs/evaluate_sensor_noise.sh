#!/bin/bash
# L0 sensor-noise CPU stage, both datasets. Run after all three extraction jobs.
# Request: gpus 0, cpus 4, mem 48G.
set -euo pipefail
source "$(dirname "$0")/_env.sh"
for DATASET in burn_scars sen1floods11; do
    python3 -m scripts.evaluate_sensor_noise --dataset "$DATASET" --outputs-root outputs
done
