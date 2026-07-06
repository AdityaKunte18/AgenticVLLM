#!/usr/bin/env python3
"""Extract offline signals for MAST 1.1 (Disobey Task Specification) from a
HyperAgent trace. Pure text/heuristic -- no gold patch, no LLM.

Signals (all derivable from the trace alone, i.e. inference-realistic):
  no_real_diff     : agent finished without producing a concrete code patch
  editor_no_patch  : editor was invoked but no diff resulted (claimed-not-done)
  wrong_target     : edited file(s) not referenced/implied by the problem text
  workaround_lang  : final answer recommends a workaround/upgrade instead of a fix
"""
import re, json, os, glob

WORKAROUND = re.compile(
    r"\b(as a workaround|work ?around|recommend|alternativ|upgrade|update to|"
    r"newer version|instead you (?:can|could|should)|you (?:can|could|should) (?:update|upgrade|use))\b",
    re.I)

def _problem(tj):
    m = re.search(r'problem_statement:\s*(.*?)(?:\nHyperAgent_|\n\S+ - INFO)', tj, re.S)
    return (m.group(1) if m else tj[:2000])

def _edited_files(tj):
    return set(re.findall(r'editor(?:_\w+)?\._run\(\s*relative_file_path=["\']([^"\']+)["\']', tj))

def _opened_files(tj):
    return set(re.findall(r'open_file(?:_\w+)?\._run\(\s*relative_file_path=["\']([^"\']+)["\']', tj))

def features(tj):
    prob = _problem(tj)
    edited = _edited_files(tj)
    n_editor_calls = len(re.findall(r'editor(?:_\w+)?\._run\(', tj))
    has_diff = ("diff --git" in tj) or ("<<<<<<< SEARCH" in tj)
    tail = tj[-4000:]
    # wrong_target: for each edited file, is its stem/dir echoed in the problem text?
    def referenced(fp):
        stem = os.path.splitext(os.path.basename(fp))[0]
        parts = [p for p in re.split(r'[\\/]', fp) if p and p not in ("a", "b")]
        return (stem and stem in prob) or any(p in prob for p in parts if len(p) > 3)
    wrong_target = bool(edited) and not any(referenced(f) for f in edited)
    return {
        "no_real_diff":    (not has_diff) or (n_editor_calls == 0),
        "editor_no_patch": (n_editor_calls > 0) and (not has_diff),
        "wrong_target":    wrong_target,
        "workaround_lang": bool(WORKAROUND.search(tail)),
        "_edited":         sorted(edited),
        "_n_editor_calls": n_editor_calls,
        "_has_diff":       has_diff,
    }

if __name__ == "__main__":
    labels = {x["instance_id"]: x for x in json.load(open("data/labels.json"))}
    split = json.load(open("data/split.json"))
    rows = []
    for fp in sorted(glob.glob("data/traces/*.txt")):
        inst = os.path.basename(fp)[:-4]
        f = features(open(fp).read())
        rows.append((inst, labels[inst]["label_1_1"], f))
    for grp in ("train", "test"):
        members = set(split[grp])
        print(f"\n===== {grp.upper()} (label | no_diff editor_no_patch wrong_tgt workaround | edited) =====")
        for inst, y, f in sorted(rows, key=lambda r: -r[1]):
            if inst not in members: continue
            flags = f"{int(f['no_real_diff'])} {int(f['editor_no_patch'])} {int(f['wrong_target'])} {int(f['workaround_lang'])}"
            mark = "POS" if y else "neg"
            print(f"  {mark} [{flags}]  {inst:<34} edited={f['_edited'] or '(none)'}")
