#!/bin/bash
# Full pytest suite. Request: gpus 0, cpus 2, mem 8G, time 00:15:00.
set -euo pipefail
source "$(dirname "$0")/_env.sh"
python3 -m pytest tests -q
