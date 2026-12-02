"""Score discovery of reusable workflow memberships, not every semantic task type.

Prediction: {"groups":[{"members":["task-id", ...]}, ...]}.
Unassigned instances are abstentions/background. Unknown or duplicated task IDs
are invalid. Only observed work with independent source components is scored.
"""
import argparse,json
from collections import Counter,defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
def pairs(rows):
    n=len(rows)
    def count(c):return sum(k*(k-1)//2 for k in c.values())
    c=Counter(r["component_id"] for r in rows)
    f=Counter(r["case_family_id"] for r in rows if r.get("case_family_id"))
    overlap=Counter((r["component_id"],r["case_family_id"]) for r in rows if r.get("case_family_id"))
    return n*(n-1)//2-count(c)-count(f)+count(overlap)
def grouped(rows,key):
    d=defaultdict(list)
    for r in rows:
        k=key(r)
        if k is not None:d[k].append(r)
    return sum(pairs(v) for v in d.values())
def score(ref,pred):
    ids={r["id"]:r for r in ref}
    if len(ids)!=len(ref):raise ValueError("duplicate reference ID")
    assign={}
    for n,g in enumerate(pred["groups"]):
        for i in g["members"]:
            if i not in ids:raise ValueError("unknown predicted instance: "+i)
            if i in assign:raise ValueError("duplicate prediction: "+i)
            assign[i]=n
    rows=[r for r in ref if r["status"]=="observed" and r.get("eligible",True)]
    positive=grouped(rows,lambda r:r["workflow_id"])
    predicted=grouped(rows,lambda r:assign.get(r["id"]))
    tp=grouped(rows,lambda r:(r["workflow_id"],assign[r["id"]])
               if r["workflow_id"] is not None and r["id"] in assign else None)
    total=pairs(rows);fp=predicted-tp;fn=positive-tp;tn=total-tp-fp-fn
    def frac(a,b):return a/b if b else None
    return {"TP":tp,"FP":fp,"FN":fn,"TN":tn,"precision":frac(tp,tp+fp),"recall":frac(tp,tp+fn),
            "f1":frac(2*tp,2*tp+fp+fn),"accuracy":frac(tp+tn,total),
            "observed_instances":len(rows),"reference_positive_pairs":positive,
            "eligible_pairs":total,"predicted_pairs":predicted,
            "assigned_observed_instances":sum(r["id"] in assign for r in rows),
            "coverage":frac(sum(r["id"] in assign for r in rows),len(rows)),
            "definition":"Pair precision/recall for reusable workflow discovery; background not considered a shared workflow."}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("prediction",type=Path)
    p.add_argument("--reference",type=Path,default=HERE/"reference_labels.jsonl")
    p.add_argument("--out",type=Path);a=p.parse_args()
    ref=[json.loads(l) for l in a.reference.read_text("utf-8-sig").splitlines() if l.strip()]
    result=score(ref,json.loads(a.prediction.read_bytes()))
    t=json.dumps(result,ensure_ascii=False,indent=2)+"\n";print(t,end="")
    if a.out:a.out.write_text(t,encoding="utf8")
if __name__=="__main__":main()
