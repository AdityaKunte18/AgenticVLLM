#!/usr/bin/env bash
# Robust rgkey A/B: runs job / rgkey(subagent) / rgkey(subagent_tool) against a
# fresh single-GPU vllm-continuum server per mode, and reads the prefix-cache
# hit rate straight from the server /metrics counters (this fork returns
# usage.prompt_tokens_details=null, so the client-side metric stays 0).
#
# Run from the repo root, inside the vllm-continuum venv. Prereqs:
#   - HF_HOME pointing at the model cache; HF_TOKEN if the model is gated
#   - fastapi==0.116.1 starlette==0.41.3 pinned (newer versions 500 every request)
#
# Override defaults via env, e.g.:
#   MODEL=Qwen/Qwen2.5-Coder-14B-Instruct GPU=0.60 RATE=3.0 bash scripts/run_rgkey_experiment.sh
set -u
export PATH="$HOME/.local/bin:$PATH"

MODEL="${MODEL:-Qwen/Qwen2.5-Coder-14B-Instruct}"
TRACES="${TRACES:-hyperagent-replay/trajectories/*_human.json}"
OUT="${OUT:-runs_rgkey}"
RATE="${RATE:-3.0}"; MAXLEN="${MAXLEN:-32768}"; GPU="${GPU:-0.60}"
TURNS="${TURNS:-40}"; COMP="${COMP:-256}"; TP="${TP:-1}"
PORT="${PORT:-8000}"; B="http://127.0.0.1:${PORT}"
mkdir -p "$OUT"

metric(){ curl -s "$B/metrics" | awk -v k="$1" '$0 ~ "^"k"\\{" {print $2}'; }
wait_ready(){ for i in $(seq 1 80); do curl -sf "$B/v1/models" >/dev/null 2>&1 && return 0; sleep 5; done; return 1; }
# kill -9 "vllm serve" orphans EngineCore/VllmWorker children that keep the GPU;
# kill those too, then poll until the GPU is actually free before the next server.
killall_vllm(){ pkill -9 -f "vllm serve"; pkill -9 -f EngineCore; pkill -9 -f VllmWorker; pkill -9 -f "multiprocessing.spawn"; }
wait_gpu_free(){ for i in $(seq 1 40); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits|head -1); [ "${u:-9999}" -lt 1500 ] && { echo "gpu free ${u}MiB"; return 0; }; sleep 5; done; echo "gpu busy $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits|head -1)MiB"; }

run_mode(){  # $1=CONTINUUM_RG_MODE  $2=RG_KEY_RECIPE  $3=label
  local mode="$1" recipe="$2" label="$3"
  echo "############ LABEL=$label MODE=$mode RECIPE=$recipe $(date +%T) ############"
  killall_vllm 2>/dev/null; sleep 5; wait_gpu_free
  CONTINUUM_RG_MODE="$mode" nohup vllm serve "$MODEL" --scheduling-policy continuum \
    --host 127.0.0.1 --port "$PORT" --gpu-memory-utilization "$GPU" \
    --max-model-len "$MAXLEN" --tensor-parallel-size "$TP" > "$OUT/server_${label}.log" 2>&1 &
  wait_ready || { echo "SERVER_NOT_READY $label"; tail -4 "$OUT/server_${label}.log"; return 1; }
  local q0 h0 q1 h1
  q0=$(metric vllm:prefix_cache_queries_total); h0=$(metric vllm:prefix_cache_hits_total)
  RG_KEY_RECIPE="$recipe" python hyperagent-replay/tools/concurrent_replay.py "$TRACES" \
    --model "$MODEL" --base-url "$B/v1" --arrival-rate "$RATE" --max-model-len "$MAXLEN" \
    --max-turns "$TURNS" --max-completion-tokens "$COMP" --output "$OUT/${label}.json" 2>&1 | tail -2
  q1=$(metric vllm:prefix_cache_queries_total); h1=$(metric vllm:prefix_cache_hits_total)
  python3 - "$label" "$q0" "$h0" "$q1" "$h1" "$OUT" <<PY
import json, sys
label, q0, h0, q1, h1, out = sys.argv[1:7]
q = float(q1) - float(q0 or 0); h = float(h1) - float(h0 or 0)
rate = 100.0 * h / q if q else 0.0
s = json.load(open(f"{out}/{label}.json"))["summary"]
rec = {"label": label, "prefix_cache_hit_pct": round(rate, 2),
       "jct_mean_s": round(s.get("jct_mean_s", 0), 2), "jct_p95_s": round(s.get("jct_p95_s", 0), 2),
       "system_e2e_latency_s": round(s.get("system_e2e_latency_s", 0), 2),
       "gpu_util_mean_pct": round(s.get("gpu_util_mean_pct", 0), 2),
       "num_jobs_ok": s.get("num_jobs_ok"), "num_requests": s.get("num_requests")}
open(f"{out}/metrics_{label}.json", "w").write(json.dumps(rec, indent=2))
print("RESULT", json.dumps(rec))
PY
  killall_vllm 2>/dev/null; sleep 8
}

run_mode job   v2            job
run_mode rgkey subagent      subagent
run_mode rgkey subagent_tool subagent_tool
echo "ALL_DONE $(date +%T)"
echo "Per-mode summaries: $OUT/metrics_*.json (compare prefix_cache_hit_pct vs job)"
