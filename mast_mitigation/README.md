# Detecting MAST failure mode 1.1 (Disobey Task Specification) in HyperAgent traces

Proof-of-concept for the detect-then-mitigate methodology: analyze human/LLM-labelled
HyperAgent traces, learn to **detect** a specific failure mode on 70% of the data, and
evaluate on the held-out 30%. This round covers **detection only** (offline, no re-run).

## Data
- Source: MAST `MAD_full_dataset.json` (HuggingFace `mcemri/MAD`), HyperAgent subset =
  **30 traces** (Claude, SWE-Bench-Lite). Each record carries the full agent trajectory
  **and** MAST's 14-mode LLM-judge labels — self-contained, no repo-file join needed.
- Ground truth for 1.1 = MAST's LLM-judge label (`mast_annotation["1.1"]`).
- **7 positives / 23 negatives.** Seeded stratified 70/30 split (`data/split.json`):
  **21 train (5 pos) / 9 test (2 pos)**.
- `data/traces/*.txt` = raw trajectories; `data/labels.json` = all 14-mode labels.

## What 1.1 looks like here (from the 5 training positives + human notes)
The agent's final solution does **not satisfy the issue's concrete requirement**:
| trace | failure |
|---|---|
| django-11179 | found the right method but never implemented the patch |
| django-10924 | edited the **wrong file** (form field vs model field) |
| flask-4992 | editor claimed an edit that was never made |
| matplotlib-24265 | implemented an alternative solution |
| seaborn-3407 | requirement not actually satisfied |

## Detector 1 — heuristic (offline, no LLM): `extract_features.py`
Surface signals derivable from the trace alone: no real diff produced, editor-claimed-
no-patch, edited file not referenced by the issue, workaround/upgrade language.

**Result: it does not work.** The failure is semantic, not surface-visible.

| split | positives | precision | recall | F1 |
|---|---|---|---|---|
| train | 5 | 0.43 | 0.60 | 0.50 |
| **test** | 2 | **0.00** | **0.00** | **0.00** |

The two test positives produced diffs, edited plausibly-referenced files, and used no
workaround language — yet still disobeyed the spec. Surface heuristics can't see "wrong
logic / wrong target / alternative solution."

## Detector 2 — LLM-judge (the real detector): `llm_judge.py`
Mirrors MAST's own LLM-as-judge, grounded in the official 1.1 definition + the failure
signatures above (prompt calibrated on the 5 train positives only). Feeds the judge the
task spec + the agent's edit calls + the end of the trajectory.

```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-ant-...
python llm_judge.py --split test     # held-out eval; writes judge_preds_test.json
```
Not yet run here (no API key in this environment). Default model `claude-sonnet-4-6`
(override with `JUDGE_MODEL`, e.g. `claude-opus-4-8`).

## Takeaways
1. **Detection of 1.1 requires semantic judgment** — surface heuristics fail on held-out
   data (0/2 recall). This scopes the problem: cheap rules won't do it.
2. The LLM-judge is the credible detector; script is ready to run with a key.
3. **Caveat: tiny N** (7 positives → 2 test positives). Results are illustrative of the
   *methodology*, not statistically strong. To strengthen: pull HyperAgent traces from
   more MAS/benchmarks in MAD, or use MAST's larger cross-system 1.1 set.

## Non-AI heuristics: when they work (and the label-quality trap)
Question: can we detect without an LLM? Findings:

- **Semantic modes (1.1): no.** Surface heuristics F1=0 on test; even a gold-patch
  file-overlap oracle F1=0 (test positives edited the *correct* file with wrong logic;
  a negative, django-11742, edited the *wrong* file yet wasn't 1.1). Irreducibly semantic.
- **Mechanical modes (1.3 Step Repetition): yes** — `detect_step_repetition.py` (repeated
  Planner thought / tool call / subgoal). **BUT only when validated against the HUMAN
  labels**, not the MAD LLM-judge labels:

  | labels used | test recall | precision | F1 |
  |---|---|---|---|
  | MAD LLM-judge (`mast_annotation["1.3"]`) | 0.00 | 0.00 | 0.00 |
  | **human (`note.options` "Step repetition")** | **1.00** | 0.67 | **0.80** |

- **Root cause = label quality.** MAST's own `definitions.txt` example of step repetition,
  matplotlib-23563 (Planner repeats the identical thought 10x), is labelled with **zero**
  failures in MAD. The MAD HyperAgent labels are LLM-judge-generated, only 30 traces, and
  demonstrably miss clear mechanical failures. Use the human `note.options`
  (`data/human_labels.json`) for mechanical modes.

### Most reliable non-AI detector: Trajectory Restart (2.1) -- `detect_trajectory_restart.py`
Signal: HyperAgent re-initializes its tools on restart, so `count("Initialized tools") >= 2`.
One line, validated against the human "Trajectory restart" flag (28 traces, 70/30):

| split | recall | precision | F1 |
|---|---|---|---|
| train | 1.00 | 1.00 | 1.00 |
| test  | 1.00 | 0.80 | 0.89 |

Whole set: 12/12 restarts caught, 1 false positive (django-10924 re-inits 11x). It is also
the most common failure mode. (No-verification / 3.2 was checked too but is low-precision:
`pytest` mentions cleanly mark *verified* traces, but many un-verified negatives also have
zero pytest, so pytest==0 over-fires.)

**Bottom line:** non-AI heuristics are the right tool for *mechanical* modes -- Trajectory
Restart (F1 0.89) and Step Repetition (F1 0.80) both work when validated against *human*
labels; *semantic* modes (disobey task spec) need an LLM-judge. And the current MAD labels
are too noisy/small to validate any detector on their own.

## Next (mitigation, once detection is trusted)
1.1's natural mitigation is a **task-spec-compliance gate**: before HyperAgent terminates,
an LLM check compares the produced patch against the issue's stated requirement; on
"disobey", force a revision turn. Validating that it *improves outcomes* needs a live
HyperAgent re-run (Docker SWE-bench harness) — deferred per the detection-first scope.
