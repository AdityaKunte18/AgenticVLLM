#!/usr/bin/env python3
"""Mitigation prototype for MAST 2.1 Conversation Reset in HyperAgent.

Root cause (from the traces): on reset HyperAgent re-initializes its instance and
loses the context it had built -- so it re-explores from scratch (reset traces use
~5x the Planner turns of clean runs).

The "reset guard": intercept the re-initialization and CARRY FORWARD what the agent
already learned, so the Planner continues informed instead of restarting blind.

This module works purely on the recorded trace (offline). It:
  1. segments the trajectory at each reset boundary,
  2. extracts per-segment state (files opened/edited, subgoals attempted),
  3. builds the carry-forward payload a live guard would re-inject after a reset,
  4. measures redundant re-exploration (files re-opened that were already seen) --
     the waste the guard would eliminate.

WHERE IT HOOKS IN A LIVE RUN: HyperAgent/src/hyperagent/ -- at the point the
Planner re-initializes the instance/tools, prepend `build_carry_forward(history)`
to the new context instead of starting empty.
"""
import re, json, glob, os
from detect_conversation_reset import reset_points

OPEN_RE   = re.compile(r'open_file(?:_\w+)?\._run\(\s*relative_file_path=["\']([^"\']+)["\']')
EDIT_RE   = re.compile(r'editor(?:_\w+)?\._run\(\s*relative_file_path=["\']([^"\']+)["\']')
SUBGOAL_RE = re.compile(r'Subgoal:\s*(.+)')

def segments(tj):
    """Split the trace into [pre-reset, post-reset-1, ...] text blocks."""
    lines = tj.split("\n")
    pts = reset_points(tj)
    bounds = pts[1:] if len(pts) > 1 else []      # cut points = each real reset
    segs, start = [], 0
    for b in bounds:
        segs.append("\n".join(lines[start:b])); start = b
    segs.append("\n".join(lines[start:]))
    return segs

def seg_state(seg):
    return {
        "opened":   [m for m in OPEN_RE.findall(seg)],
        "edited":   [m for m in EDIT_RE.findall(seg)],
        "subgoals": [s.strip()[:80] for s in SUBGOAL_RE.findall(seg)],
    }

def build_carry_forward(prior_segments):
    """The payload a live reset-guard would re-inject after a reset."""
    files, subgoals = [], []
    for s in prior_segments:
        st = seg_state(s)
        for f in st["opened"] + st["edited"]:
            if f not in files: files.append(f)
        subgoals += st["subgoals"]
    return {"files_already_located": files, "subgoals_already_attempted": subgoals}

def analyze(tj):
    segs = segments(tj)
    if len(segs) < 2:
        return None                                # no reset
    seen, total_opens, redundant = set(), 0, 0
    for k, s in enumerate(segs):
        opens = seg_state(s)["opened"]
        for f in opens:
            total_opens += 1
            if k > 0 and f in seen:                # opened again after a reset
                redundant += 1
            seen.add(f)
    cf = build_carry_forward(segs[:-1])
    return {"n_segments": len(segs), "n_resets": len(segs) - 1,
            "total_file_opens": total_opens, "redundant_reopens": redundant,
            "redundant_pct": round(100 * redundant / total_opens, 1) if total_opens else 0.0,
            "carry_forward": cf}

if __name__ == "__main__":
    human = json.load(open("data/human_labels.json"))
    y = lambda i: str(human.get(i, {}).get("Trajectory restart", "no")).lower() == "yes"
    tot_o = tot_r = 0
    print("Reset traces -- redundant re-exploration the guard would eliminate:\n")
    for fp in sorted(glob.glob("data/traces/*.txt")):
        inst = os.path.basename(fp)[:-4]
        if not y(inst): continue
        a = analyze(open(fp).read())
        if not a: continue
        tot_o += a["total_file_opens"]; tot_r += a["redundant_reopens"]
        print(f"  {inst:<34} resets={a['n_resets']:>2} opens={a['total_file_opens']:>3} "
              f"redundant={a['redundant_reopens']:>3} ({a['redundant_pct']}%) "
              f"carry_fwd_files={len(a['carry_forward']['files_already_located'])}")
    print(f"\nACROSS RESET TRACES: {tot_r}/{tot_o} file-opens were redundant re-exploration "
          f"({100*tot_r/tot_o:.0f}%) -- eliminated by carrying state forward.")
