export WORK=/scratch/vt20/vt20_tmp_comp554_p1
export APO_WORK=$WORK/apo
export APO_BACKUP=$WORK/backup
export PIP_CACHE_DIR=$WORK/apo/cache/pip
export PATH="$WORK/tools/bin:$PATH"
cd "$WORK/repo/code"
export TRITON_HOME=$WORK/apo/cache
export VLLM_CACHE_ROOT=$WORK/apo/cache/vllm
export TORCHINDUCTOR_CACHE_DIR=$WORK/apo/cache/inductor
export FLASHINFER_WORKSPACE_BASE=$WORK/apo/cache
export HF_HOME=$WORK/apo/hf
export XDG_CACHE_HOME=$WORK/apo/cache
export VLLM_VENV=$WORK/apo/venvs/vllm-cu129
export UV_PYTHON_INSTALL_DIR=$WORK/apo/uv-python
export UV_CACHE_DIR=$WORK/apo/cache/uv
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export VLLM_USE_FLASHINFER_SAMPLER=0   # driver 535 cannot load FlashInfer sampling kernel (see logs/vllmtest-3299277-*.log)
