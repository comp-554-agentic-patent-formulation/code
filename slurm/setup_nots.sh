#!/usr/bin/env bash
# One-time setup on a NOTS login node, run from the repository copy under $SHARED_SCRATCH:
#   cd $SHARED_SCRATCH/$USER/apo/repo && bash slurm/setup_nots.sh
#
# Nothing large goes to $HOME (small quota; job I/O there can get jobs killed): the project venv,
# the vLLM venv, uv's Python and cache and the Hugging Face weights all live under $APO_WORK
# (= $SHARED_SCRATCH/$USER/apo). Roughly 60 GB there in total, 0 GB extra in $HOME besides uv.
set -euo pipefail
source slurm/nots_env.sh
apo_require_scratch

mkdir -p results/logs   # sbatch needs the --output directory to exist

# 1. uv (single ~40 MB binary in ~/.local/bin; no root needed)
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Project environment (Python 3.12, pinned by .python-version / uv.lock) -> ./.venv on scratch
uv sync

# 3. Separate vLLM environment: vLLM pins its own torch/CUDA build, so keep it apart.
uv venv --python 3.12 "$VLLM_VENV"
VIRTUAL_ENV="$VLLM_VENV" uv pip install vllm

# 4. Check Hugging Face access to the gated Gemma weights (needs HF_TOKEN; see README).
if "$VLLM_VENV/bin/python" -c "from huggingface_hub import hf_hub_download as d; d('google/gemma-3-12b-it','config.json')" 2>/dev/null; then
  echo "Gemma access OK"
else
  echo "WARNING: cannot read google/gemma-3-12b-it. Accept the licence on its Hugging Face page and export HF_TOKEN." >&2
fi

echo "setup done. Space used under $APO_WORK: $(du -sh "$APO_WORK" | cut -f1); home: $(du -sh "$HOME" 2>/dev/null | cut -f1)"
