# Detecting MAST failure modes in HyperAgent traces (non-AI)

A detect-then-mitigate study on HyperAgent runs, using the MAST failure taxonomy
(*Why Do Multi-Agent Systems Fail?*, arXiv:2503.13657). The headline result is a
**non-AI (no-LLM) detector for one failure mode** that works with high accuracy.

---

## 1. The failure mode: **2.1 Conversation Reset**

*Definition (MAST): "unexpected or unwarranted restarting of a dialogue,
potentially losing context and progress."* In the human annotation checklist this
is the **"Trajectory restart"** flag.

In HyperAgent this happens when the run **restarts from scratch mid-task** — it
re-initializes the whole agent instance (fresh tools, empty context) and re-explores,
throwing away what it had already learned. It's a costly failure: reset traces use
**~5× the Planner turns** of clean runs, and **82% of their file-opens are redundant
re-exploration** (re-reading files they'd already seen).

## 2. The heuristic (non-AI, one line)

> **Count the `"Initialized tools"` log lines. If there is more than one (≥ 2), the
> trajectory was restarted.**

Why it works: HyperAgent logs `"Initialized tools"` exactly once per instance
setup, so a clean run logs it once and every restart logs it again. The signal is
purely structural — no LLM, no semantics. (`detect_conversation_reset.py`)

## 3. Results

Ground truth = the human `note.options` "Trajectory restart" label (28 HyperAgent
traces: 12 reset, 16 no-reset).

**Whole set (28 traces):**

| precision | recall | F1 | accuracy |
|---|---|---|---|
| 0.92 | 1.00 | 0.96 | 0.96 |

Confusion matrix: TP 12, FN 0, TN 15, FP 1 (the one false positive, django-10924,
re-initializes 11× for an unrelated reason).

**Held-out (seeded 70/30 split — threshold never tuned on these):**

| split | precision | recall | F1 |
|---|---|---|---|
| train (19) | 1.00 | 1.00 | 1.00 |
| **test (9)** | 0.80 | **1.00** | **0.89** |

On the 9 unseen traces (4 reset, 5 no-reset) it caught **all 4 resets** (100% recall)
with 1 false positive — **8/9 correct**.

**Live run (fresh HyperAgent execution, exact ground truth):** the harness
re-instantiated HyperAgent 4× (3 true resets); the detector read the live log and
reported **3 resets — exact match.**

Accuracy figure: `plots/reset_detector_accuracy.png` (regenerate with
`python make_reset_plots.py`).

## Mitigation prototype — `reset_guard.py`

Since the harm is *lost context*, the fix is a **reset guard**: on restart, carry
forward what the agent already learned (files located, subgoals attempted) instead
of starting blind. Offline, the guard reconstructs that carry-forward payload from a
trace and removes the 82% redundant re-exploration by construction. Live validation
(does it lift solve-rate?) needs the Docker SWE-bench harness and is deferred.
See `CONVERSATION_RESET.md`.

---

## Which failure modes are non-AI-detectable? (context)

We tested several. The dividing line is **structural vs. semantic**:

| mode | non-AI detector | why |
|---|---|---|
| **2.1 Conversation Reset** | yes — F1 0.96 | structural (tool re-init count) |
| **1.3 Step Repetition** | yes — F1 0.80 | structural (repeated thought/call) — `detect_step_repetition.py` |
| 1.1 Disobey Task Spec | no | semantic (right file + real diff but wrong logic) → needs LLM-judge (`llm_judge.py`) |
| 1.2 Disobey Role, 3.2 No-Verification, … | no | semantic; surface signals don't separate |

**Two findings worth flagging:**
1. **Structural failures** (restart, repetition) leave mechanical fingerprints in the
   log → cheap non-AI heuristics work. **Semantic failures** (obeyed the spec? verified
   correctly?) need an LLM-judge.
2. **Label quality matters.** The MAST *LLM-judge* labels (HuggingFace `mcemri/MAD`,
   HyperAgent subset) are noisy — e.g. MAST's own textbook step-repetition example
   (matplotlib-23563) is labelled with *zero* failures there. Validate against the
   **human** `note.options` labels, not the LLM-judge ones.

## Files
- `detect_conversation_reset.py` — the 2.1 detector (headline result)
- `reset_guard.py` — mitigation prototype + waste analysis
- `detect_step_repetition.py` — non-AI 1.3 detector
- `extract_features.py`, `llm_judge.py` — 1.1 heuristic (fails) + LLM-judge
- `make_reset_plots.py` — accuracy figure
- `data/` — 30 HyperAgent traces, human + LLM-judge labels, splits, eval json
- `plots/reset_detector_accuracy.png`
- `CONVERSATION_RESET.md` — full detect→mitigate writeup
