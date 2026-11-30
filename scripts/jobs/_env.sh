# Sourced by the job wrappers. Jobs submitted through job_requests/ see only
# the project directory (no /data, /outputs binds), so run from the project
# root and point the model-weight caches at data/ inside it.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export HF_HOME="$PWD/data/hf_cache"
export TORCH_HOME="$PWD/data/torch_cache"
export HF_HUB_OFFLINE=1  # all weights are already cached; never download inside a job
echo "[job] project root: $PWD | host: $(hostname) | $(date)"
