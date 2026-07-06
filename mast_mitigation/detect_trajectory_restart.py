#!/usr/bin/env python3
"""Non-AI detector for Trajectory Restart (MAST 2.1 Conversation Reset) in
HyperAgent traces. The most reliable non-AI detector found so far.

Signal: HyperAgent re-initializes its tool stack when the trajectory restarts,
so the count of "Initialized tools" log lines is 1 for a clean run and >=2 when
the agent restarts. One line, no LLM.

Validated against the HUMAN label (data/human_labels.json, note.options
"Trajectory restart"), seeded 70/30 over 28 traces:
    train: recall 1.00 precision 1.00 F1 1.00
    test : recall 1.00 precision 0.80 F1 0.89   (whole set: 12/12 caught, 1 FP)
"""
import re, json, glob, os

def detect(tj):
    """1 = trajectory restart present."""
    return int(len(re.findall(r'Initialized tools', tj)) >= 2)

if __name__ == "__main__":
    human = json.load(open("data/human_labels.json"))
    y = lambda i: int(str(human.get(i, {}).get("Trajectory restart", "no")).lower() == "yes")
    tp = fp = tn = fn = 0
    for fp_ in sorted(glob.glob("data/traces/*.txt")):
        inst = os.path.basename(fp_)[:-4]
        if inst not in human: continue
        p = detect(open(fp_).read()); t = y(inst)
        tp += t & p; fp += (1 - t) & p; tn += (1 - t) & (1 - p); fn += t & (1 - p)
        flag = "  <-- FP" if (p and not t) else ("  <-- FN" if (t and not p) else "")
        print(f"  human={t} pred={p}  {inst}{flag}")
    P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0
    print(f"\nwhole set: TP={tp} FP={fp} FN={fn} TN={tn} | precision={P:.2f} recall={R:.2f}")
