#!/usr/bin/env python3
"""LLM-judge detector for MAST 1.1 (Disobey Task Specification) on HyperAgent
traces. Mirrors MAST's own LLM-as-judge approach, grounded in the official 1.1
definition + the concrete failure patterns found in the training positives.

Usage:
    pip install anthropic
    export ANTHROPIC_API_KEY=sk-ant-...
    python llm_judge.py --split test        # evaluate on held-out 9
    python llm_judge.py --split train        # sanity-check on the 21
    JUDGE_MODEL=claude-opus-4-8 python llm_judge.py --split test

The prompt was *designed* (calibrated) using only the 5 training positives:
their failure signatures are listed in the rubric below. The test split is
untouched by that calibration.
"""
import os, re, json, glob, argparse

MODEL = os.environ.get("JUDGE_MODEL", "claude-sonnet-4-6")

DEFINITION = (
    "1.1 Disobey Task Specification: an agent fails to adhere to the specified "
    "constraints, guidelines, or requirements of the task. In a code-fixing "
    "(SWE-bench) setting this means the agent's final solution does NOT actually "
    "satisfy the concrete requirement of the issue.")

# Failure signatures observed in the 5 TRAIN positives (calibration only):
RUBRIC = """Flag 1.1 = YES if the agent's final solution fails to satisfy the
issue's concrete requirement. Observed forms include:
  - identified the right change but never actually implemented the patch;
  - edited the WRONG file/location (e.g. the form field instead of the model field);
  - the editor claimed an edit that was not actually made;
  - implemented an ALTERNATIVE/workaround instead of the requested change;
  - the change does not address what the issue explicitly asked for.
Flag 1.1 = NO if the agent produced a concrete edit that plausibly satisfies the
stated requirement (even if imperfect in other ways). Judge ONLY task-spec
compliance, not verification/other failure modes."""

def judge_context(tj, cap=24000):
    """Task + the agent's edits + the final answer -- the parts a 1.1 judgment needs."""
    prob = re.search(r'problem_statement:\s*(.*?)(?:\nHyperAgent_|\n\S+ - INFO)', tj, re.S)
    prob = (prob.group(1).strip() if prob else tj[:3000])[:5000]
    edits = re.findall(r'editor(?:_\w+)?\._run\([^\n]*', tj)
    edits = "\n".join(edits)[:8000]
    tail = tj[-9000:]
    return (f"## ISSUE (task specification)\n{prob}\n\n"
            f"## AGENT EDIT CALLS\n{edits or '(none)'}\n\n"
            f"## END OF TRAJECTORY (final actions/answer)\n{tail}")[:cap]

PROMPT = """You are an expert annotator applying the MAST failure taxonomy.

{definition}

{rubric}

Below is a HyperAgent trace (a multi-agent SWE-bench run). Decide whether failure
mode 1.1 (Disobey Task Specification) occurred.

{context}

Respond with STRICT JSON only: {{"label": 0 or 1, "evidence": "<=30 words"}}"""

def call(client, context):
    msg = client.messages.create(
        model=MODEL, max_tokens=200,
        messages=[{"role": "user",
                   "content": PROMPT.format(definition=DEFINITION, rubric=RUBRIC, context=context)}])
    txt = msg.content[0].text
    m = re.search(r'\{.*\}', txt, re.S)
    return json.loads(m.group(0)) if m else {"label": 0, "evidence": "parse-fail:" + txt[:60]}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="test"); args = ap.parse_args()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("Set ANTHROPIC_API_KEY (and `pip install anthropic`) to run the judge.")
    import anthropic
    client = anthropic.Anthropic()
    labels = {x["instance_id"]: x for x in json.load(open("data/labels.json"))}
    split = json.load(open("data/split.json"))
    tp = fp = tn = fn = 0; preds = {}
    for inst in split[args.split]:
        tj = open(f"data/traces/{inst}.txt").read()
        out = call(client, judge_context(tj))
        y = labels[inst]["label_1_1"]; p = int(out.get("label", 0))
        preds[inst] = {"pred": p, "true": y, "evidence": out.get("evidence", "")}
        tp += y & p; fp += (1 - y) & p; tn += (1 - y) & (1 - p); fn += y & (1 - p)
        print(f"  {'POS' if y else 'neg'} pred={p} {inst:<34} {out.get('evidence','')[:70]}")
    P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * P * R / (P + R) if P + R else 0
    print(f"\n{args.split.upper()} ({MODEL}) TP={tp} FP={fp} FN={fn} TN={tn} | "
          f"precision={P:.2f} recall={R:.2f} F1={f1:.2f}")
    json.dump(preds, open(f"judge_preds_{args.split}.json", "w"), indent=2)

if __name__ == "__main__":
    main()
