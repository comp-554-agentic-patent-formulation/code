#!/usr/bin/env bash
# One-time setup on a NOTS login node. Run from the repository root.
#   bash slurm/setup_nots.sh
set -euo pipefail

# 1. uv (user-local install; no root needed)
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2. Project environment (Python 3.12, pinned by .python-version / uv.lock)
uv sync

# 3. Separate vLLM environment: vLLM pins its own torch/CUDA build, so keep it apart.
VLLM_VENV=${VLLM_VENV:-$HOME/venvs/vllm}
uv venv --python 3.12 "$VLLM_VENV"
VIRTUAL_ENV="$VLLM_VENV" uv pip install vllm

# 4. Data: the processed files are small; copy them from a laptop instead of re-downloading:
#    rsync -av data/processed data/raw/patentscore <netid>@nots.rice.edu:<repo>/data/
#    (data/raw/hupd/sample/2016 is needed only to rebuild the corpus; ~1.5 GB extracted)
#
# 5. Gemma weights are gated: accept the licence at https://huggingface.co/google/gemma-3-12b-it
#    and `export HF_TOKEN=...` (or `huggingface-cli login`) before submitting jobs.
echo "setup done"
