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

# Slurm can assign physical devices other than 0 and 1.
IFS=, read -r gpu_gen gpu_judge rest <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
[[ -n "$gpu_gen" && -n "$gpu_judge" && "$gpu_gen" != "$gpu_judge" ]] || {
  echo "This job needs two visible GPUs on the same node." >&2
  exit 1
}
for port in 8000 8001; do
  if curl --max-time 2 -s "http://127.0.0.1:$port/v1/models" >/dev/null; then
    echo "Port $port is already in use. Refusing to reuse another job's server." >&2
    exit 1
  fi
done
source "$VLLM_VENV/bin/activate"

CUDA_VISIBLE_DEVICES="$gpu_gen" vllm serve "$GEN_MODEL" --host 127.0.0.1 --port 8000 --max-model-len 8192 \
  --gpu-memory-utilization 0.90 --seed 0 --disable-log-requests > "$LOG_DIR/vllm_generator.log" 2>&1 &
echo $! > "$LOG_DIR/vllm_generator.pid"

CUDA_VISIBLE_DEVICES="$gpu_judge" vllm serve "$JUDGE_MODEL" --host 127.0.0.1 --port 8001 --max-model-len 8192 \
  --gpu-memory-utilization 0.90 --seed 0 --disable-log-requests > "$LOG_DIR/vllm_judge.log" 2>&1 &
echo $! > "$LOG_DIR/vllm_judge.pid"

deactivate

for port in 8000 8001; do
  for i in $(seq 1 120); do
    for pidfile in "$LOG_DIR"/vllm_*.pid; do
      if ! kill -0 "$(cat "$pidfile")" 2>/dev/null; then
        echo "vLLM process exited. Check ${pidfile%.pid}.log" >&2
        exit 1
      fi
    done
    if curl --max-time 5 -sf "http://127.0.0.1:$port/v1/models" > /dev/null; then
      echo "vLLM on port $port is up"; break
    fi
    sleep 10
    if [ "$i" -eq 120 ]; then echo "vLLM on port $port did not start; see $LOG_DIR" >&2; exit 1; fi
  done
done
