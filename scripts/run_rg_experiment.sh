#!/usr/bin/env bash
# Run the binding-grouped continuum RG experiment on a RunPod GPU pod.
#
# Prereqs on the pod:
#   - PyTorch + CUDA 12.x -devel image (toolkit needed to install the vLLM fork)
#   - export HF_TOKEN=...        (gated Llama repo)
#   - run this on the SAME host as vllm serve (so nvidia-smi sees the GPUs)
#
# Usage:
#   cd /workspace/AgenticVLLM
#   export HF_TOKEN=hf_xxx
#   bash scripts/run_rg_experiment.sh
#
# Override defaults via env, e.g.:
#   MODEL=Qwen/Qwen2.5-Coder-14B-Instruct TP=1 MAXLEN=32768 \
#   ARRIVAL_RATES="0.5 1.0 2.0" bash scripts/run_rg_experiment.sh
set -euo pipefail

MODEL="${MODEL:-meta-llama/Llama-3.1-70B-Instruct}"
TP="${TP:-4}"                       # tensor-parallel size (= #GPUs)
MAXLEN="${MAXLEN:-32768}"
GPU_UTIL="${GPU_UTIL:-0.90}"
PORT="${PORT:-8000}"
ARRIVAL_RATES="${ARRIVAL_RATES:-1.0}"   # space-separated sweep
EXTRA_SERVE_ARGS="${EXTRA_SERVE_ARGS:-}"  # e.g. "--quantization fp8" for 2xGPU
TRACES="${TRACES:-hyperagent-replay/trajectories/*_human.json}"
OUTDIR="${OUTDIR:-runs}"
BASE_URL="http://127.0.0.1:${PORT}/v1"

mkdir -p "$OUTDIR"

echo "=== Installing (one-time; skip if already installed) ==="
if ! python -c "import vllm" 2>/dev/null; then
  # VLLM_USE_PRECOMPILED reuses prebuilt CUDA kernels -> only Python is rebuilt.
  VLLM_USE_PRECOMPILED=1 pip install -e vllm-continuum
fi
pip install -e hyperagent-replay

wait_ready() {
  echo "Waiting for vLLM at $BASE_URL ..."
  for _ in $(seq 1 120); do
    if curl -sf "$BASE_URL/models" >/dev/null 2>&1; then echo "ready"; return 0; fi
    sleep 5
  done
  echo "ERROR: server did not become ready" >&2; return 1
}

run_mode() {  # $1 = server CONTINUUM_RG_MODE (job|binding|rgkey) ; $2 = client RG_KEY_RECIPE (optional)
  local mode="$1"
  local recipe="${2:-v2}"
  echo ""
  echo "############################################################"
  echo "### CONTINUUM_RG_MODE=$mode  RG_KEY_RECIPE=$recipe"
  echo "############################################################"
  CONTINUUM_RG_MODE="$mode" vllm serve "$MODEL" \
    --scheduling-policy continuum \
    --port "$PORT" \
    --tensor-parallel-size "$TP" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len "$MAXLEN" \
    $EXTRA_SERVE_ARGS > "$OUTDIR/server_${mode}.log" 2>&1 &
  local server_pid=$!
  trap 'kill $server_pid 2>/dev/null || true' RETURN
  wait_ready

  for rate in $ARRIVAL_RATES; do
    local out="$OUTDIR/${mode}_rate${rate}.json"
    echo "--- driver: mode=$mode arrival_rate=$rate -> $out ---"
    RG_KEY_RECIPE="$recipe" python hyperagent-replay/tools/concurrent_replay.py "$TRACES" \
      --model "$MODEL" \
      --base-url "$BASE_URL" \
      --arrival-rate "$rate" \
      --max-model-len "$MAXLEN" \
      --output "$out"
  done

  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  trap - RETURN
  sleep 10   # let the port/GPU free before next mode
}

run_mode job
run_mode binding
run_mode rgkey subagent_tool   # server groups on rg_key; client sets rg_key=(sub_agent,tool_signature)

echo ""
echo "=== COMPARISON (latency / JCT / GPU util) ==="
echo "NOTE: for prefix-cache reuse read the server /metrics counters per mode"
echo "      (vllm:prefix_cache_hits_total / queries_total); see run_rgkey_experiment.sh."
python - "$OUTDIR" "$ARRIVAL_RATES" <<'PY'
import json, os, sys
outdir, rates = sys.argv[1], sys.argv[2].split()
modes = ("job", "binding", "rgkey")
keys = ["system_e2e_latency_s", "throughput_jobs_per_s",
        "jct_mean_s", "jct_p95_s", "jct_p99_s",
        "request_latency_p95_s", "gpu_util_mean_pct", "gpu_util_max_pct"]
for rate in rates:
    print(f"\n# arrival_rate = {rate}")
    hdr = f"{'metric':<30}" + "".join(f"{m:>14}" for m in modes) + f"{'rgkey vs job':>14}"
    print(hdr)
    data = {}
    for mode in modes:
        fp = os.path.join(outdir, f"{mode}_rate{rate}.json")
        data[mode] = json.load(open(fp))["summary"] if os.path.exists(fp) else {}
    for k in keys:
        vals = [data[m].get(k) for m in modes]
        cells = "".join(f"{v:>14.2f}" if isinstance(v, (int, float)) else f"{str(v):>14}" for v in vals)
        base, rg = data["job"].get(k), data["rgkey"].get(k)
        delta = f"{100.0*(rg-base)/base:>13.1f}%" if isinstance(base, (int, float)) and isinstance(rg, (int, float)) and base else f"{'':>14}"
        print(f"{k:<30}{cells}{delta}")
PY
echo ""
echo "Raw per-run JSON in $OUTDIR/."
