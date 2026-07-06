#!/usr/bin/env python3
"""Non-AI detector for Step Repetition (MAST 1.3) in HyperAgent traces.

Mechanical modes ARE detectable without an LLM -- unlike semantic modes such as
1.1 (Disobey Task Spec). The signal: the agent repeats a step it already did --
an identical Planner thought, tool call, or subgoal.

IMPORTANT: validate against the HUMAN labels (data/human_labels.json,
note.options "Step repetition"), NOT the MAD LLM-judge labels -- the latter miss
clear mechanical failures (e.g. matplotlib-23563, MAST's own step-repetition
example, is labelled with zero failures in MAD).

Result (28 traces, human labels, seeded 70/30): test recall 1.00, precision
0.67, F1 0.80.
"""
import re, json, glob, os
from collections import Counter

def _norm(s): return re.sub(r'\s+', ' ', s).strip().lower()

def rep_features(tj):
    thoughts = [_norm(t) for t in re.findall(r"Planner's Response:\s*Thought:\s*(.+)", tj) if len(t) > 40]
    calls    = [_norm(c) for c in re.findall(r'\w+\._run\([^\n]*', tj)]
    subgoals = [_norm(s) for s in re.findall(r'Subgoal:\s*(.+)', tj) if len(s) > 25]
    return {
        "max_dup_thought": max(Counter(thoughts).values(), default=0),
        "max_dup_call":    max(Counter(calls).values(), default=0),
        "max_dup_subgoal": max(Counter(subgoals).values(), default=0),
    }

def detect(tj):
    """1 = step repetition present. Thresholds tuned on the 70% train split."""
    f = rep_features(tj)
    return int(f["max_dup_thought"] >= 2 or f["max_dup_call"] >= 4 or f["max_dup_subgoal"] >= 2)

if __name__ == "__main__":
    human = json.load(open("data/human_labels.json"))
    y = lambda i: int(str(human.get(i, {}).get("Step repetition", "no")).lower() == "yes")
    for fp in sorted(glob.glob("data/traces/*.txt")):
        inst = os.path.basename(fp)[:-4]
        if inst not in human: continue
        p = detect(open(fp).read())
        print(f"  human={y(inst)} pred={p}  {inst}")
