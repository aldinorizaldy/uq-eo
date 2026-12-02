#!/bin/bash
# Session-9 follow-ups (CPU): labelled-target calibration curve and
# post-hoc recalibration of probabilities.
set -eu
source "$(dirname "$0")/_env.sh"
python3 -m scripts.evaluate_target_labels --outputs-root outputs
python3 -m scripts.evaluate_recalibration --outputs-root outputs
