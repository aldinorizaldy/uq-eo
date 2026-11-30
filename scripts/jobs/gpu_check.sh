#!/bin/bash
# Minimal job-protocol check: GPU visible, and torch can use CUDA.
set -u
nvidia-smi
python3 -c 'import torch; print(torch.cuda.is_available())'
