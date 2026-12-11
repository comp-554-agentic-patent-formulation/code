#!/usr/bin/env bash
#SBATCH --job-name=apo-experiments
#SBATCH --partition=commons            # NOTS default pool (24 h max); "long" allows 72 h
#SBATCH --account=commons              # check with: sacctmgr show assoc cluster=nots user=$USER
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:2                   # GPU 0: generator, GPU 1: judge (>=24 GB each; A40/L40S/A100/H100)
#SBATCH --time=24:00:00
#SBATCH --output=results/logs/%x-%j.out
#
# Full experiment pipeline on one NOTS GPU node. Every stage is resumable: if the job hits its
# time limit, resubmit the same script and finished (condition, patent) pairs are skipped.
#
#   sbatch slurm/run_experiments.slurm            # everything
#   STAGES="optimize evaluate" sbatch slurm/run_experiments.slurm
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/nots_env.sh          # everything large on $SHARED_SCRATCH; submit from the scratch copy
apo_require_scratch
mkdir -p results/logs
export APO_PROFILE=nots

STAGES=${STAGES:-"prepare optimize evaluate rq2 analysis"}

bash slurm/start_vllm.sh
trap 'kill $(cat results/logs/vllm_generator.pid results/logs/vllm_judge.pid) 2>/dev/null || true; apo_backup_results' EXIT

for stage in $STAGES; do
  echo "=== stage: $stage ($(date))"
  case $stage in
    prepare)  uv run python -m apo.run prepare ;;
    optimize) uv run python -m apo.run optimize --conditions all ;;
    evaluate) uv run python -m apo.run evaluate --stage all ;;
    rq2)      uv run python -m apo.rq2 --n-pedantic 3710 --n-dkg 1500 --n-hupd 6000 ;;
    analysis) uv run python -m apo.analysis.report --runs results/runs && uv run python -m apo.analysis.writeup --runs results/runs --rq2 results/rq2 ;;
    *) echo "unknown stage $stage"; exit 1 ;;
  esac
done
echo "all stages done ($(date))"
