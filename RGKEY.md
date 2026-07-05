# rgkey resource-group scheduling (sub_agent / sub_agent+tool)

This branch adds a third continuum admission mode, `CONTINUUM_RG_MODE=rgkey`,
that coalesces same-`rg_key` requests, and two client key recipes so `rg_key`
can encode the **sub-agent** (and optionally the **tool signature**) of each
HyperAgent turn. Goal: test whether grouping requests by agent role improves
prefix-cache reuse on top of continuum's existing per-job KV pinning.

It builds on the existing `binding` RG (prefill/decode). The `rg_key` request
field was already plumbed end-to-end; the gap was only that the scheduler never
read it.

## What changed

| File | Change |
|------|--------|
| `vllm-continuum/vllm/v1/core/sched/scheduler.py` | `_preferred_binding()` → `_preferred_group()` returning `(attr, value)`; `CONTINUUM_RG_MODE` maps `binding`→`binding_type`, `rgkey`→`rg_key`. |
| `vllm-continuum/vllm/v1/core/sched/request_queue.py` | `peek/pop_request` take `preferred_group=(attr, value)` and match `getattr(r, attr)`. Pinned-KV reuse still wins first; grouping only re-orders the job-FCFS fallback. |
| `hyperagent-replay/src/hyperagent_replay/replay_reuse.py` | `RG_KEY_RECIPE`: `subagent` (= sub_agent only), `subagent_tool` (= `sub_agent\|tool_signature`); default `v2` unchanged. |
| `hyperagent-replay/tools/concurrent_replay.py` | surfaces `prefix_cache_hit_pct` from per-turn cached tokens. |
| `scripts/run_rg_experiment.sh` | adds the `rgkey` arm + 3-way comparison. |
| `scripts/run_rgkey_experiment.sh` | robust runner that reads hit-rate from `/metrics` and includes the fixes below. |

## How the two knobs pair

- **Server:** `CONTINUUM_RG_MODE=rgkey` — the scheduler prefers to admit waiting
  requests whose `rg_key` matches the running batch's dominant `rg_key`.
- **Client:** `RG_KEY_RECIPE=subagent` or `subagent_tool` — the replay driver
  computes `rg_key` per turn and sends it via `extra_body`.

`CONTINUUM_RG_MODE=job` (default) reproduces the plain per-job baseline exactly.

## Running it

```bash
# build (single GPU, precompiled kernels)
git clone -b <this-branch> <this-repo> && cd AgenticVLLM
uv venv --python 3.12 vllm-continuum/.venv && source vllm-continuum/.venv/bin/activate
VLLM_USE_PRECOMPILED=1 uv pip install -e vllm-continuum
uv pip install -e hyperagent-replay hf_transfer 'transformers==4.57.1' \
  'fastapi==0.116.1' 'starlette==0.41.3'
export HF_HOME=/path/to/hf   # model cache

# run the A/B (job vs rgkey-subagent vs rgkey-subagent_tool)
bash scripts/run_rgkey_experiment.sh
# -> runs_rgkey/metrics_*.json ; compare prefix_cache_hit_pct against job
```

## Gotchas (baked into `run_rgkey_experiment.sh`)

- **Pin `fastapi==0.116.1 starlette==0.41.3`.** Newer versions make every request
  500 via prometheus-fastapi-instrumentator (`_IncludedRouter has no attribute 'path'`).
- **Read cache hits from `/metrics`.** This fork returns
  `usage.prompt_tokens_details=null`, so the client-side `prefix_cache_hit_pct`
  stays 0. Use `vllm:prefix_cache_hits_total / vllm:prefix_cache_queries_total`
  on a fresh-server-per-mode.
- **Kill the workers.** `kill -9 "vllm serve"` orphans `EngineCore`/`VllmWorker`
  children that keep holding GPU memory, so the next server fails with
  "Free memory … less than desired GPU memory utilization". `pkill` those too
  and poll the GPU free before starting the next server.
- **Use gpu-util ≈ 0.60.** ~0.50 can deadlock the engine under this workload
  (pinning + extreme KV pressure); 0.60 forces eviction but stays stable.

## Result (Qwen2.5-Coder-14B, 1×H100, 27 MAST traces @3.0/s, gpu-util 0.60)

All three RG keys are **null** — no latency/throughput gain, and prefix-cache
reuse is flat for the agent-keyed variants:

| RG key | prefix-cache hit vs job | JCT mean | latency/throughput |
|--------|------------------------|----------|--------------------|
| binding (prefill/decode) | +4.2pp | flat | flat |
| (sub_agent, tool_signature) | −0.16pp | flat | flat |
| sub_agent-only | +0.07pp | flat | flat |

**Why:** continuum already pins each job's KV cache and admits pinned/active work
first, so the RG only re-orders the rarely-used FCFS fallback. More
fundamentally, the reusable prefix in HyperAgent is intra-job (repo context +
conversation history, already captured by pinning); the cross-job mass an
agent-key targets is just the shared role prompt — too small to matter. binding
nudged cache hits +4pp but it bought no speedup and is a single-run figure.
