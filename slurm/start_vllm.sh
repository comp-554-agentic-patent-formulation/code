#!/usr/bin/env bash
# Start the generator and judge vLLM servers on one GPU node and wait until both answer.
# Generator (Qwen2.5-7B-Instruct) on GPU 0, port 8000; judge (Gemma 3 12B) on GPU 1, port 8001.
# Both expose the OpenAI-compatible API the code expects (profile "nots" in config/default.yaml).
#
# Needs: a venv with vLLM (see slurm/setup_nots.sh) and HF_TOKEN for gated Gemma weights.
set -euo pipefail

source "$(dirname "$0")/nots_env.sh"   # weights and caches on $SHARED_SCRATCH
GEN_MODEL=${GEN_MODEL:-Qwen/Qwen2.5-7B-Instruct}
JUDGE_MODEL=${JUDGE_MODEL:-google/gemma-3-12b-it}
LOG_DIR=${LOG_DIR:-results/logs}
mkdir -p "$LOG_DIR"

source "$VLLM_VENV/bin/activate"

CUDA_VISIBLE_DEVICES=0 vllm serve "$GEN_MODEL" --port 8000 --max-model-len 8192 \
  --gpu-memory-utilization 0.90 --seed 0 --disable-log-requests > "$LOG_DIR/vllm_generator.log" 2>&1 &
echo $! > "$LOG_DIR/vllm_generator.pid"

CUDA_VISIBLE_DEVICES=1 vllm serve "$JUDGE_MODEL" --port 8001 --max-model-len 8192 \
  --gpu-memory-utilization 0.90 --seed 0 --disable-log-requests > "$LOG_DIR/vllm_judge.log" 2>&1 &
echo $! > "$LOG_DIR/vllm_judge.pid"

deactivate

for port in 8000 8001; do
  for i in $(seq 1 120); do
    if curl -sf "http://localhost:$port/v1/models" > /dev/null; then
      echo "vLLM on port $port is up"; break
    fi
    sleep 10
    if [ "$i" -eq 120 ]; then echo "vLLM on port $port did not start; see $LOG_DIR" >&2; exit 1; fi
  done
done
