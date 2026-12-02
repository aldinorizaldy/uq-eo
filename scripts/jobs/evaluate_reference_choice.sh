#!/bin/bash
# Reference-choice transfer matrix (original runs + U-Net seeds if cached). CPU only.
set -eu
source "$(dirname "$0")/_env.sh"
python3 -m scripts.evaluate_reference_choice --outputs-root outputs
