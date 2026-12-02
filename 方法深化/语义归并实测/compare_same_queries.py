"""Compare lexical and model decisions on the exact observed query set; no calls."""
from collections import Counter
from pathlib import Path
import json,argparse
HERE=Path(__file__).resolve().parent
METHOD=HERE.parent
def lines(p):return [json.loads(x) for x in p.read_text("utf8").splitlines() if x.strip()]
def key(a,b):return tuple(sorted((a,b)))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",type=Path,default=HERE/"run_active_clean_v2");a=p.parse_args()
    r={x["id"]:x for x in lines(METHOD/"复用工作流复核/reference_labels.jsonl") if x.get("eligible") and x["status"]=="observed"}
    audit={key(x["left"],x["right"]):x for x in lines(METHOD/"工作流归并实测/run_v1/pair_audit.jsonl")}
    old=json.loads((METHOD/"工作流归并实测/run_v1/prediction_receipt.json").read_bytes())
    judgments=lines(a.run/"judgments.jsonl")
    def eligible(k):
        x,y=[r[i] for i in k]
        return x["component_id"]!=y["component_id"] and not (x.get("case_family_id") and x["case_family_id"]==y.get("case_family_id"))
    q={key(x["left"],x["right"]):x for x in judgments if eligible(key(x["left"],x["right"]))}
    truth={k for k in q if r[k[0]]["workflow_id"] is not None and r[k[0]]["workflow_id"]==r[k[1]]["workflow_id"]}
    model={k for k,x in q.items() if x["valid"] and x["decision"]=="same"}
    def score(s):
        tp=len(s&truth);fp=len(s-truth);fn=len(truth-s)
        return {"positive":len(s),"TP":tp,"FP":fp,"FN":fn,"precision":tp/len(s) if s else None,
                "recall":tp/len(truth) if truth else None,"f1":2*tp/(2*tp+fp+fn) if tp+fp+fn else None}
    baseline={};counter={}
    for name,h in old["heuristics"].items():
        rule=h["thresholds"]
        s={k for k in q if audit[k]["goal_score"]>=rule["goal"] and audit[k]["ordered_score"]>=rule["ordered"]
           and audit[k]["step_coverage"]>=rule["coverage"] and audit[k]["aligned_steps"]>=rule["min_aligned"]}
        baseline[name]=score(s)
        counter[name]={"correct_model_only":len((model-s)&truth),"correct_script_only":len((s-model)&truth),
                       "wrong_model_only":len((model-s)-truth),"wrong_script_only":len((s-model)-truth)}
    summary={"requested_relations":len(judgments),"eligible_relations":len(q),"true_relations":len(truth),
             "distinct_tasks_touched":len({i for x in judgments for i in (x["left"],x["right"])}),
             "reference_workflows_with_true_query":len({r[k[0]]["workflow_id"] for k in truth}),
             "model":score(model),"lexical":baseline,"complementarity":counter,
             "qualification":"Same selected-pair diagnostic, not a random semantic benchmark or full workflow performance."}
    (a.run/"same_query_comparison.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
