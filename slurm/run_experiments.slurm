#!/usr/bin/env bash
#SBATCH --job-name=apo-experiments
#SBATCH --partition=commons            # NOTS default pool (24 h max); "long" allows 72 h
#SBATCH --account=commons              # check with: sacctmgr show assoc cluster=nots user=$USER
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:2                   # GPU 0: generator, GPU 1: judge (prefer >=32 GB per device)
#SBATCH --time=24:00:00
#SBATCH --output=results/logs/%x-%j.out
#
# Full experiment pipeline on one NOTS GPU node. Every stage is resumable: if the job hits its
# time limit, resubmit the same script and finished (condition, patent) pairs are skipped.
#
#   STAGES=pilot sbatch slurm/run_experiments.slurm  # isolated end-to-end smoke test
#   sbatch slurm/run_experiments.slurm               # full study
#   STAGES="optimize evaluate" sbatch slurm/run_experiments.slurm
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/nots_env.sh          # everything large on $SHARED_SCRATCH; submit from the scratch copy
apo_require_scratch
mkdir -p results/logs
export APO_PROFILE=nots PYTHONUNBUFFERED=1
unset APO_GENERATOR_URL APO_JUDGE_URL APO_GENERATOR_MODEL APO_JUDGE_MODEL GEN_MODEL JUDGE_MODEL
export LOG_DIR="results/logs/$SLURM_JOB_ID${SLURM_RESTART_COUNT:+-$SLURM_RESTART_COUNT}"
mkdir -p "$LOG_DIR"
STAGES=${STAGES:-"prepare optimize evaluate rq2 analysis"}
echo "commit $(git rev-parse HEAD 2>/dev/null || echo unknown), job $SLURM_JOB_ID, stages $STAGES"
for input in data/processed/pedantic.jsonl data/raw/patentscore/PatentScore.csv; do
  [[ -s "$input" ]] || { echo "Missing $input. Run bash slurm/setup_nots.sh first." >&2; exit 1; }
done
if [[ ! -s data/processed/hupd_corpus.jsonl ]] && ! compgen -G 'data/raw/hupd/sample/2016/*.json' >/dev/null; then
  echo "Missing HUPD. Run bash slurm/setup_nots.sh first." >&2
  exit 1
fi

cleanup() {
  for pidfile in "$LOG_DIR"/vllm_*.pid; do
    if [[ -s "$pidfile" ]]; then kill "$(cat "$pidfile")" 2>/dev/null || true; fi
  done
  apo_backup_results
}
trap cleanup EXIT
if [[ "$STAGES" != analysis ]]; then
  bash slurm/start_vllm.sh
fi

# Use the already synced project environment, separate from the vLLM processes.
py=.venv/bin/python
for stage in $STAGES; do
  echo "=== stage: $stage ($(date))"
  case $stage in
    pilot)
      "$py" -m pytest -q
      "$py" -m apo.run pilot --n 5 --n-ablation 2 --max-iters 12 --out results/pilot_nots
      "$py" -m apo.run evaluate --out results/pilot_nots --stage all --validate-n 10
      "$py" -m apo.analysis.report --runs results/pilot_nots
      ;;
    prepare)  "$py" -m apo.run prepare ;;
    optimize) "$py" -m apo.run optimize --conditions all ;;
    evaluate) "$py" -m apo.run evaluate --stage all --validate-n 400 ;;
    rq2)      "$py" -m apo.rq2 --n-pedantic 3710 --n-dkg 1500 --n-hupd 6000 --out results/rq2_full ;;
    analysis)
      [[ -s results/rq2_full/rq2_summary.json ]] || { echo "Run rq2 before analysis." >&2; exit 1; }
      "$py" -m apo.analysis.report --runs results/runs
      "$py" -m apo.analysis.writeup --runs results/runs --rq2 results/rq2_full
      ;;
    *) echo "unknown stage $stage"; exit 1 ;;
  esac
done
echo "all stages done ($(date))"
