#!/usr/bin/env python3
"""Compare Opus-4.8 judge labels against the human note.options labels, per
failure mode, to calibrate how trustworthy the Opus labels are.

Run after the labeling workflow: expects opus_labels.json = list of
{instance, labels:{"1.1".."3.3":0/1}, ...}.
"""
import json

# human note.options flag  ->  MAST mode id  (only clearly-mappable, enough positives)
HUMAN_TO_MAST = {
    "Trajectory restart": "2.1",
    "Step repetition": "1.3",
    "No attempt to verify outcome": "3.2",
    "Blurring role": "1.2",
    "Derailing from task objectives": "2.3",
    "Withholding relevant information": "2.4",
    "Fail to detect ambiguities/contradictions": "2.2",
    "Ignoring good suggestions from other agent": "2.5",
    "Misalignment between internal thoughts and response message": "2.6",
    "Claiming that a task is done while it is not true.": "3.1",
}
MAST_NAME = {"1.1":"Disobey Task Spec","1.2":"Disobey Role Spec","1.3":"Step Repetition",
    "2.1":"Conversation Reset","2.2":"Fail Ask Clarification","2.3":"Task Derailment",
    "2.4":"Info Withholding","2.5":"Ignored Agent Input","2.6":"Reasoning-Action Mismatch",
    "3.1":"Premature Termination","3.2":"No/Incomplete Verif"}

def kappa(y, p):
    n = len(y); po = sum(a==b for a,b in zip(y,p))/n
    py1 = sum(y)/n; pp1 = sum(p)/n
    pe = py1*pp1 + (1-py1)*(1-pp1)
    return (po-pe)/(1-pe) if pe < 1 else 1.0, po

def main():
    opus = {r["instance"]: r["labels"] for r in json.load(open("opus_labels.json"))}
    human = json.load(open("data/human_labels.json"))
    insts = [i for i in human if i in opus]
    print(f"comparing {len(insts)} traces\n")
    print(f"{'mode':<26}{'human+':>7}{'opus+':>6}{'agree%':>8}{'kappa':>7}{'TP':>4}{'FP':>4}{'FN':>4}")
    for flag, mid in HUMAN_TO_MAST.items():
        y = [int(str(human[i].get(flag,"no")).lower()=="yes") for i in insts]
        p = [int(opus[i].get(mid,0)) for i in insts]
        if sum(y)==0: continue
        k, po = kappa(y, p)
        tp=sum(a&b for a,b in zip(y,p)); fp=sum((1-a)&b for a,b in zip(y,p)); fn=sum(a&(1-b) for a,b in zip(y,p))
        print(f"{mid} {MAST_NAME.get(mid,''):<22}{sum(y):>5}{sum(p):>6}{100*po:>7.0f}%{k:>7.2f}{tp:>4}{fp:>4}{fn:>4}")
    # overall micro across mapped modes
    Y=[]; P=[]
    for flag,mid in HUMAN_TO_MAST.items():
        for i in insts:
            Y.append(int(str(human[i].get(flag,"no")).lower()=="yes")); P.append(int(opus[i].get(mid,0)))
    k,po=kappa(Y,P)
    print(f"\nOVERALL (mapped modes): agreement {100*po:.0f}%, kappa {k:.2f}")

if __name__ == "__main__":
    main()
