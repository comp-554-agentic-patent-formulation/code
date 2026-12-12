# Sourced by every NOTS script. Keeps everything large off $HOME.
#
# Rice scratch guidance: https://kb.rice.edu/147979
# Keep active jobs and model caches on scratch. Back up the smaller outputs
# separately because scratch can be purged.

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
  if ! rsync -a --exclude 'cache/' results/ "$APO_BACKUP/"; then
    echo "Backup failed. Copy results from $PWD/results before scratch is purged." >&2
    return 1
  fi
  echo "results copied to $APO_BACKUP ($(du -sh "$APO_BACKUP" | cut -f1))"
}

apo_require_scratch() {
  case "$PWD/" in
    "$SHARED_SCRATCH"/*) ;;
    *) echo "Run this from the repository copy under \$SHARED_SCRATCH, not $PWD" >&2; exit 1 ;;
  esac
}
