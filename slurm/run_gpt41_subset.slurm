#!/usr/bin/env bash
#SBATCH --job-name=apo-gpt41
#SBATCH --partition=commons            # NOTS default pool (24 h max); "long" allows 72 h
#SBATCH --account=commons              # check with: sacctmgr show assoc cluster=nots user=$USER
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:2                   # only the local judge needs a GPU; GPU 0 is left idle
#SBATCH --time=8:00:00
#SBATCH --output=results/logs/%x-%j.out
#
# Optional comparison with the original paper: GPT-4.1 as the generator on a small subset,
# judged by the same local Gemma judge. Needs OPENAI_API_KEY in the environment.
# Results go to results/runs_gpt41 so they never mix with the open-weight runs.
#
# Rough budget for 10 patents x full (100 iterations) + self_refine:
#   ~1,300 calls x ~1.6k tokens ~= 2M tokens.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/nots_env.sh          # everything large on $SHARED_SCRATCH; submit from the scratch copy
apo_require_scratch
mkdir -p results/logs
export APO_PROFILE=openai
: "${OPENAI_API_KEY:?set OPENAI_API_KEY}"
N=${N:-10}

bash slurm/start_vllm.sh   # starts the judge (the generator server is unused but harmless)
trap 'kill $(cat results/logs/vllm_generator.pid results/logs/vllm_judge.pid) 2>/dev/null || true; apo_backup_results' EXIT

uv run python -m apo.run optimize --conditions full,self_refine --n "$N" --out results/runs_gpt41
uv run python -m apo.run evaluate --stage collect,auto,patentscore,judge,pairwise --out results/runs_gpt41
uv run python -m apo.analysis.report --runs results/runs_gpt41
