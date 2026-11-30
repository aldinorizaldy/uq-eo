#!/bin/bash
# L0 sensor-noise GPU stage for one model. args: <dataset> <model>, one of
#   burn_scars ssl4eo | sen1floods11 prithvi | sen1floods11 unet
# Request: gpus 1, cpus 8, mem 48G.
set -euo pipefail
DATASET="${1:?usage: extract_sensor_noise.sh <dataset> <model>}"
MODEL="${2:?usage: extract_sensor_noise.sh <dataset> <model>}"
source "$(dirname "$0")/_env.sh"

if [ "$DATASET" = burn_scars ]; then
    CLEAN=outputs/burn_scars_cache; CKPT=outputs/burn_scars_decoders
else
    CLEAN="outputs/sen1floods11_cache_$MODEL"; CKPT=outputs/sen1floods11_unet
fi

python3 -m scripts.extract_sensor_noise \
    --dataset "$DATASET" --model "$MODEL" \
    --data-root "data/$DATASET" \
    --clean-cache-dir "$CLEAN" \
    --checkpoint-dir "$CKPT" \
    --prithvi-dir data/prithvi_sen1floods11 \
    --output-dir "outputs/sensor_noise_${DATASET}_${MODEL}"
