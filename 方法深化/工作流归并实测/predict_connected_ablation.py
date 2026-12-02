"""Diagnostic ablation: same frozen lexical thresholds, connected components.

This removes the native all-pairs consistency gate. It does not access labels.
It was added after the initial test to isolate clustering fragmentation.
"""
from pathlib import Path
from collections import defaultdict
import json
from time import perf_counter
HERE=Path(__file__).resolve().parent
RUN=HERE/"run_v1"
def main():
    receipt=json.loads((RUN/"prediction_receipt.json").read_bytes())
    rows=[json.loads(l) for l in (RUN/"pair_audit.jsonl").read_text("utf8").splitlines()]
    for name,h in receipt["heuristics"].items():
        t0=perf_counter();rule=h["thresholds"];parent={}
        def find(i):
            parent.setdefault(i,i)
            if parent[i]!=i:parent[i]=find(parent[i])
            return parent[i]
        count=0
        for row in rows:
            if (row["goal_score"]>=rule["goal"] and row["ordered_score"]>=rule["ordered"]
                and row["step_coverage"]>=rule["coverage"] and row["aligned_steps"]>=rule["min_aligned"]):
                a,b=find(row["left"]),find(row["right"])
                if a!=b:parent[a]=b
                count+=1
        groups=defaultdict(list)
        for i in sorted(parent):groups[find(i)].append(i)
        pred={"groups":[{"members":v} for v in groups.values() if len(v)>1],
              "thresholds":rule,"accepted_candidate_edges":count,"model_calls":0,"seconds":perf_counter()-t0,
              "qualification":"Connected-component diagnostic; no semantic verification or complete-link guard."}
        (RUN/("prediction_"+name+"_connected.json")).write_text(json.dumps(pred,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
        print(name,len(pred["groups"]),count)
if __name__=="__main__":main()
