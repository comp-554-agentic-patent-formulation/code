#!/bin/bash
#SBATCH --job-name=apo-experiments
#SBATCH --partition=commons
#SBATCH --account=commons
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:lovelace:2
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=results/logs/%x-%j.out
# vt20 NOTS wrapper: runs the repo's unchanged slurm/run_experiments.slurm but keeps the SQLite
# LLM cache on node-local /tmp (SQLite locking on NFS stalled all workers in Cache.put, job 3316077).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
P1=/scratch/vt20/vt20_tmp_comp554_p1
STORE=$P1/cachestore
DB=llm_cache.sqlite
LOCAL=/tmp/vt20_apo_cache_$SLURM_JOB_ID
PY=$PWD/.venv/bin/python
SNAP="$PY $P1/jobs/cache_snapshot.py"
mkdir -p "$STORE" results/logs
echo "wrapper: job $SLURM_JOB_ID on $(hostname), $(date -Is), local cache $LOCAL"
others=$(squeue -h -u "$USER" -t R -n apo-experiments -o %i | grep -vx "$SLURM_JOB_ID" || true)
[[ -z "$others" ]] || { echo "wrapper: another apo-experiments job is running ($others); refusing" >&2; exit 1; }
[[ -L results/cache ]] && rm results/cache
if [[ -d results/cache ]]; then
  if [[ -s results/cache/$DB ]]; then
    [[ ! -s $STORE/$DB ]] || { echo "wrapper: both results/cache and $STORE hold a cache; refusing" >&2; exit 1; }
    $SNAP "results/cache/$DB" "$STORE/$DB"
  fi
  mv results/cache "$P1/cache_nfs_old_$SLURM_JOB_ID"
fi
(umask 077; mkdir -p "$LOCAL")
if [[ -s $STORE/$DB ]]; then cp "$STORE/$DB" "$LOCAL/$DB"; fi
ln -s "$LOCAL" results/cache
echo "wrapper: results/cache -> $LOCAL ($(du -h "$LOCAL" | cut -f1))"
snapshot() { [[ -s "$LOCAL/$DB" ]] && $SNAP "$LOCAL/$DB" "$STORE/$DB" || echo "wrapper: snapshot skipped/failed ($(date -Is))"; }
finish() {
  set +e
  [[ -n "${LOOP:-}" ]] && kill "$LOOP" 2>/dev/null
  snapshot
  [[ -L results/cache ]] && rm results/cache
  rm -rf "$LOCAL"
  echo "wrapper: finished $(date -Is)"
}
trap finish EXIT
trap 'echo "wrapper: USR1 (time limit near), snapshot"; snapshot' USR1
( while sleep 1200; do snapshot; done ) &
LOOP=$!
bash slurm/run_experiments.slurm &
CHILD=$!
while true; do
  set +e; wait "$CHILD"; rc=$?; set -e
  kill -0 "$CHILD" 2>/dev/null || break
done
echo "wrapper: run_experiments.slurm exited with $rc"
exit "$rc"
