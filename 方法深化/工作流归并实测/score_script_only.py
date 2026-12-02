"""Evaluate frozen no-model predictions after prediction has finished."""
from pathlib import Path
from itertools import combinations
from collections import Counter,defaultdict
from statistics import median
from hashlib import sha256
import argparse,json,sys

HERE=Path(__file__).resolve().parent
REFDIR=HERE.parent/"复用工作流复核"
sys.path.insert(0,str(REFDIR))
from evaluate_reuse import score,pairs
def read(p):return json.loads(p.read_bytes())
def read_lines(p):return [json.loads(l) for l in p.read_text("utf8").splitlines() if l.strip()]
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
def eligible_pair(x,y):
    return (x["component_id"]!=y["component_id"] and not
            (x.get("case_family_id") and x["case_family_id"]==y.get("case_family_id")))
def same(x,y):return x.get("workflow_id") is not None and x["workflow_id"]==y.get("workflow_id")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=HERE/"run_v1")
    p.add_argument("--reference",type=Path,default=REFDIR/"reference_labels.jsonl")
    p.add_argument("--input",type=Path,default=REFDIR/"归并输入.json")
    a=p.parse_args()
    receipt=read(a.run/"prediction_receipt.json")
    assert receipt["model_calls"]==0 and not receipt["label_file_accessed"]
    assert receipt["input_sha256"]==sha256(a.input.read_bytes()).hexdigest()
    task_input={x["id"]:x for x in read(a.input)["instances"]}
    ref=read_lines(a.reference);r={x["id"]:x for x in ref if x["status"]=="observed" and x.get("eligible",True)}
    assert set(r)==set(task_input)
    refgroups=defaultdict(list)
    for x in r.values():
        if x["workflow_id"]:refgroups[x["workflow_id"]].append(x)
    npos=sum(pairs(g) for g in refgroups.values())
    total=pairs(list(r.values()))
    true_pairs={tuple(sorted((x["id"],y["id"]))) for g in refgroups.values() for x,y in combinations(g,2) if eligible_pair(x,y)}
    assert len(true_pairs)==npos
    true_counts=Counter(r[i]["workflow_id"] for i,j in true_pairs)
    candidates={}
    for name in ("lexical","equal_budget_lexical","expanded"):
        edges={tuple(sorted(e)) for e in read_lines(a.run/("candidates_"+name+".jsonl"))}
        assert all(x in r and y in r and x!=y for x,y in edges)
        valid={p for p in edges if eligible_pair(r[p[0]],r[p[1]])}
        hits=valid&true_pairs
        candidates[name]={"candidate_pairs":len(edges),"eligible_candidate_pairs":len(valid),
                          "TP":len(hits),"FP":len(valid)-len(hits),"FN":npos-len(hits),
                          "precision":len(hits)/len(valid) if valid else None,
                          "recall":len(hits)/npos if npos else None,
                          "reference_workflows_hit":len({r[i]["workflow_id"] for i,j in hits}),
                          "reference_positive_instances_touched":len({i for e in hits for i in e})}
        if name=="expanded":expanded=valid
    audit={tuple(sorted((v["left"],v["right"]))):v for v in read_lines(a.run/"pair_audit.jsonl")}
    assert len(audit)==receipt["native_strict_retrieval"]["unique_candidate_pairs"]
    # Diagnostic only: the reference is used to explain losses, never to produce
    # actual predictions. In particular the oracle below is NOT a model result.
    decision_diagnosis={}
    for name,h in receipt["heuristics"].items():
        rule=h["thresholds"]
        selected={e for e,v in audit.items() if e in expanded and v["goal_score"]>=rule["goal"]
                  and v["ordered_score"]>=rule["ordered"] and v["step_coverage"]>=rule["coverage"]
                  and v["aligned_steps"]>=rule["min_aligned"]}
        tp=len(selected&true_pairs)
        decision_diagnosis[name]={"eligible_edges_above_threshold":len(selected),"TP":tp,
                                 "FP":len(selected)-tp,"recall_before_grouping":tp/npos,
                                 "precision_before_grouping":tp/len(selected) if selected else None}
    parent={i:i for i in r}
    def find(i):
        if parent[i]!=i:parent[i]=find(parent[i])
        return parent[i]
    for i,j in expanded&true_pairs:
        a1,b1=find(i),find(j)
        if a1!=b1:parent[a1]=b1
    groups=defaultdict(list)
    for i in r:
        groups[find(i)].append(i)
    oracle=score(ref,{"groups":[{"members":g} for g in groups.values() if len(g)>1]})
    oracle["fully_connected_reference_workflows"]=sum(len({find(x["id"]) for x in g})==1 for g in refgroups.values())
    oracle["qualification"]="Reference-label oracle connectivity diagnostic, NOT measured algorithm performance."
    modes={};examples={}
    modes_to_score=["native_strict","lexical_relaxed","lexical_conservative"]
    modes_to_score += [n for n in ("lexical_relaxed_connected","lexical_conservative_connected")
                       if (a.run/("prediction_"+n+".json")).exists()]
    for name in modes_to_score:
        pred=read(a.run/("prediction_"+name+".json"));m=score(ref,pred)
        positive_edges=set();pure=0;mixed=0;background=0;exact=0
        for g in pred["groups"]:
            ids=g["members"];assert len(ids)>1
            group=[r[i] for i in ids];labels={x["workflow_id"] for x in group}
            if labels=={None}:background+=1
            elif len(labels)==1:
                pure+=1;wf=next(iter(labels))
                if set(ids)=={x["id"] for x in refgroups[wf]}:exact+=1
            else:mixed+=1
            for x,y in combinations(ids,2):
                if eligible_pair(r[x],r[y]):positive_edges.add(tuple(sorted((x,y))))
        tp=positive_edges&true_pairs;fp=positive_edges-true_pairs;fn=true_pairs-positive_edges
        assert len(tp)==m["TP"] and len(fp)==m["FP"] and len(fn)==m["FN"]
        coverage=Counter(r[i]["workflow_id"] for i,j in tp)
        complete=sum(all(e in tp for e in true_pairs if r[e[0]]["workflow_id"]==w) for w in refgroups)
        per_wf=[coverage[w]/true_counts[w] for w in sorted(true_counts)]
        largest=max(coverage.items(),key=lambda kv:kv[1]) if coverage else (None,0)
        modes[name]={**m,"predicted_multi_instance_groups":len(pred["groups"]),"pure_groups":pure,
                     "mixed_groups":mixed,"background_only_groups":background,"exact_reference_groups":exact,
                     "reference_workflows_with_at_least_one_true_pair":len(coverage),
                     "reference_workflows_with_all_eligible_positive_pairs_recovered":complete,
                     "macro_workflow_pair_recall":sum(per_wf)/len(per_wf),
                     "median_workflow_pair_recall":median(per_wf),
                     "largest_reference_workflow_tp_contribution":{"workflow_id":largest[0],
                         "true_pairs":largest[1],"fraction_of_all_TP":largest[1]/len(tp) if tp else None},
                     "true_candidate_pairs_missed_at_decision_or_grouping":len((true_pairs&expanded)-positive_edges),
                     "true_pairs_never_shortlisted":len(true_pairs-expanded)}
        def item(e):
            i,j=e
            a=audit.get(e,{})
            return {"left_goal":task_input[i]["goal"],"right_goal":task_input[j]["goal"],
                    "left_operations":task_input[i]["operations"],"right_operations":task_input[j]["operations"],
                    "same_reference_workflow":same(r[i],r[j]),
                    "shortlisted":e in expanded,"scores":{k:a[k] for k in ("goal_score","ordered_score","step_coverage","aligned_steps") if k in a}}
        def pick(pool,n,key):
            return [item(e) for e in sorted(pool,key=key)[:n]]
        def high(e):
            v=audit.get(e,{})
            return (-v.get("ordered_score",0),-v.get("goal_score",0),e)
        examples[name]={"correct_merges":pick(tp,3,high),"wrong_merges":pick(fp,5,high),
                        "missed_shortlisted":pick(fn&expanded,4,high),
                        "missed_not_shortlisted":pick(fn-expanded,4,lambda e:e)}
    summary={"input_instances":len(r),"reference_workflows":len(refgroups),"eligible_pairs":total,
             "reference_positive_pairs":npos,"reference_negative_pairs":total-npos,
             "reference_sha256":sha256(a.reference.read_bytes()).hexdigest(),"receipt":receipt,
             "candidate_retrieval":candidates,"final_grouping":modes,
             "decision_diagnosis":decision_diagnosis,"oracle_connectivity_diagnostic":oracle,
             "strict_gate_diagnosis":{"candidate_pairs":len(audit),
                "missing_goal_contract":sum(x["missing_goal_contract"] for x in audit.values()),
                "rules_unchecked":sum(bool(x["rules_unchecked"]) for x in audit.values()),
                "typed_pairs_confirmed":sum(x["typed_pairs_confirmed"] for x in audit.values()),
                "one_operation_instances":sum(len(x["operations"])==1 for x in task_input.values())}}
    dump(a.run/"evaluation_summary.json",summary)
    dump(a.run/"error_examples.json",examples)
    print(json.dumps({"candidate_retrieval":candidates,"final_grouping":modes},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
