# Detect → mitigate: MAST 2.1 Conversation Reset (HyperAgent)

*2.1 Conversation Reset = "unexpected or unwarranted restarting of a dialogue,
potentially losing context and progress." (Human-checklist name: "Trajectory restart".)*

End-to-end non-AI pipeline: detect the failure, understand its cause, mitigate it.
Detection + cost + mitigation-prototype are **offline** (no LLM, no re-run). Proving
the mitigation lifts solve-rate needs a live re-run (see "Live validation").

## 1. Detection -- `detect_conversation_reset.py`
Signal (non-AI): HyperAgent re-initializes its whole instance + tools on a reset, so
`count("Initialized tools") >= 2`. Validated vs the human label, seeded 70/30 over 28
traces:

| split | recall | precision | F1 |
|---|---|---|---|
| train | 1.00 | 1.00 | 1.00 |
| test  | 1.00 | 0.80 | 0.89 |

Whole set: **12/12 resets caught, 1 false positive** (django-10924).

## 2. Mechanism (from the traces)
The Planner changes direction (sometimes "I apologize for the confusion, we should
first...") and HyperAgent **re-initializes the instance -- fresh tools, empty context.**
The Planner then re-explores from scratch. The findings the agent already had are lost
in the restart (matching the human notes: "the Navigator proposed a solution but it got
lost in the restart").

## 3. Cost (why it matters)
- Reset traces average **2.9 resets** each.
- They use **5.2x the Planner turns** of clean runs (37 vs 7 avg).
- **82% of all file-opens in reset traces are redundant re-exploration** (482/588) --
  files re-opened after a reset that were already examined before.

## 4. Mitigation -- reset guard / carry-forward -- `reset_guard.py`
Since the harm is *lost context*, don't lose it: on reset, **carry forward** what the
agent already learned instead of restarting blind. `build_carry_forward()` assembles the
payload a live guard would re-inject:
- `files_already_located` (files opened/edited before the reset)
- `subgoals_already_attempted`

Example (matplotlib-23299, 3 resets, 88% redundant re-opens) -- the guard would re-inject
10 located files **including the gold file** `lib/matplotlib/__init__.py`, so the agent
never re-locates it from scratch 3 times.

Offline, `reset_guard.py` quantifies the waste each reset causes and the exact state the
guard preserves. It removes the 82% redundant re-exploration by construction.

Two live forms:
- **preventive:** when the Planner is about to reset, instruct it to continue from
  current state rather than restart;
- **state-preserving:** allow the reset but seed the fresh instance with the carry-forward.

## 5. Live validation (deferred -- needs infra)
Where it hooks in: `HyperAgent/src/hyperagent/` at the instance/tool re-initialization
point -- prepend `build_carry_forward(history)` to the new context. To prove it improves
outcomes, re-run HyperAgent with the guard on the 12 reset instances and measure: fewer
resets, fewer Planner turns, higher SWE-bench solve rate. Requires the Docker SWE-bench
harness on a Docker-capable host (deferred per the offline scope).

## Files
`detect_conversation_reset.py` (detector, supersedes `detect_trajectory_restart.py`),
`reset_guard.py` (mitigation prototype + waste analysis), `data/` (traces, labels, split).
