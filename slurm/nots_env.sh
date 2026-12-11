# Sourced by every NOTS script. Keeps everything large off $HOME.
#
# NOTS rules (kb.rice.edu/147979): $HOME and $PROJECTS have small quotas, and jobs doing I/O on
# them "are subject to termination without notice". $SHARED_SCRATCH has no quota but may be purged,
# so the repository, environments, model weights and caches live there, and only the small result
# files are copied back to $HOME at the end of each job (see apo_backup_results).

: "${SHARED_SCRATCH:?SHARED_SCRATCH is not set; are you on NOTS?}"
export APO_WORK=${APO_WORK:-$SHARED_SCRATCH/$USER/apo}
mkdir -p "$APO_WORK"

export XDG_CACHE_HOME=$APO_WORK/cache            # pip, torch, vllm, triton and other caches
export HF_HOME=$APO_WORK/hf                      # model weights (~45 GB in total)
export UV_CACHE_DIR=$APO_WORK/uv-cache
export UV_PYTHON_INSTALL_DIR=$APO_WORK/uv-python
export VLLM_VENV=${VLLM_VENV:-$APO_WORK/venvs/vllm}
export PATH="$HOME/.local/bin:$PATH"             # the uv binary itself (~40 MB) stays in $HOME

# Copy the small result files (JSON, CSV, figures, logs; not the LLM cache) to $HOME.
APO_BACKUP=${APO_BACKUP:-$HOME/apo_results}
apo_backup_results() {
  mkdir -p "$APO_BACKUP"
  rsync -a --exclude 'cache/' results/ "$APO_BACKUP/" 2>/dev/null || cp -r results/. "$APO_BACKUP/" || true
  echo "results copied to $APO_BACKUP ($(du -sh "$APO_BACKUP" | cut -f1))"
}

apo_require_scratch() {
  case "$PWD/" in
    "$SHARED_SCRATCH"/*) ;;
    *) echo "Run this from the repository copy under \$SHARED_SCRATCH, not $PWD" >&2; exit 1 ;;
  esac
}
