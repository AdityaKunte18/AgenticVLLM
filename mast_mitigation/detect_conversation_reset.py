#!/usr/bin/env python3
"""Non-AI detector for MAST 2.1 Conversation Reset in HyperAgent traces.

(2.1 Conversation Reset = "unexpected or unwarranted restarting of a dialogue,
potentially losing context and progress." In the human annotation checklist this
is the "Trajectory restart" flag.)

Signal: HyperAgent re-initializes its whole instance + tool stack when it
restarts, so the count of "Initialized tools" log lines is 1 for a clean run and
>=2 when it resets. One line, no LLM.

Validated against the human label (data/human_labels.json, "Trajectory restart"),
seeded 70/30 over 28 traces: train F1 1.00 ; test recall 1.00 precision 0.80
F1 0.89 ; whole set 12/12 caught, 1 false positive.
"""
import re, json, glob, os

RESET_MARK = "Initialized tools"

def reset_points(tj):
    """Line indices of genuine resets (deduping consecutive/duplicated log lines)."""
    lines = tj.split("\n")
    idx = [k for k, l in enumerate(lines) if RESET_MARK in l]
    if not idx:
        return []
    return [idx[0]] + [b for a, b in zip(idx, idx[1:]) if b - a > 3]

def num_resets(tj):
    """Resets after the initial startup (0 = clean run)."""
    return max(0, len(reset_points(tj)) - 1)

def detect(tj):
    """1 = conversation reset present."""
    return int(num_resets(tj) >= 1)

if __name__ == "__main__":
    human = json.load(open("data/human_labels.json"))
    y = lambda i: int(str(human.get(i, {}).get("Trajectory restart", "no")).lower() == "yes")
    tp = fp = tn = fn = 0
    for fpath in sorted(glob.glob("data/traces/*.txt")):
        inst = os.path.basename(fpath)[:-4]
        if inst not in human: continue
        p = detect(open(fpath).read()); t = y(inst)
        tp += t & p; fp += (1 - t) & p; tn += (1 - t) & (1 - p); fn += t & (1 - p)
        note = "  <-- FP" if (p and not t) else ("  <-- FN" if (t and not p) else "")
        print(f"  human={t} pred={p} resets={num_resets(open(fpath).read())}  {inst}{note}")
    P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0
    print(f"\nwhole set: TP={tp} FP={fp} FN={fn} TN={tn} | precision={P:.2f} recall={R:.2f}")
