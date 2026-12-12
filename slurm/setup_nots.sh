#!/usr/bin/env bash
# Run from the clone under $SHARED_SCRATCH. See AGENTS.md for access and submission.
set -euo pipefail
source slurm/nots_env.sh
apo_require_scratch
mkdir -p results/logs   # Slurm opens --output before starting the job

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv sync --locked

# Keep vLLM's torch/CUDA requirements separate from the project lockfile.
if [[ ! -x "$VLLM_VENV/bin/python" ]]; then
  uv venv --python 3.12 "$VLLM_VENV"
fi
uv pip install --python "$VLLM_VENV/bin/python" vllm
uv pip freeze --python "$VLLM_VENV/bin/python" > results/logs/vllm-packages.txt

# Check access before allocating GPUs. Never print or persist the token.
if ! "$VLLM_VENV/bin/python" -c "from huggingface_hub import hf_hub_download as d; d('google/gemma-3-12b-it','config.json')"; then
  echo "Gemma check failed. Check connectivity, licence access and HF_TOKEN. See AGENTS.md." >&2
  exit 1
fi

# Git intentionally excludes the raw data and the large processed files.
bash scripts/fetch_data.sh
echo "Setup complete. Submit the NOTS pilot from this directory (see AGENTS.md)."
