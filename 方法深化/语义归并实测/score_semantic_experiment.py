"""Score completed semantic experiment checkpoints against the frozen v2 reference."""
from collections import Counter,defaultdict
from pathlib import Path
from itertools import combinations
from statistics import median
import argparse,json,sys

HERE=Path(__file__).resolve().parent
REF=HERE.parent/"复用工作流复核"
sys.path.insert(0,str(REF))
from evaluate_reuse import score,pairs

def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(s) for s in p.read_text("utf8").splitlines() if s.strip()]
def canonical(a,b):return tuple(sorted((a,b)))
def eligible(a,b):return a["component_id"]!=b["component_id"] and not (a.get("case_family_id") and a["case_family_id"]==b.get("case_family_id"))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=HERE/"run_active_v1");p.add_argument("--reference",type=Path,default=REF/"reference_labels.jsonl")
    a=p.parse_args()
    conf=read(a.run/"configuration.json")
    assert not conf["reference_labels_accessed"]
    ref=lines(a.reference);r={x["id"]:x for x in ref if x["status"]=="observed" and x.get("eligible",True)}
    by=defaultdict(list)
    for v in r.values():
        if v.get("workflow_id"):by[v["workflow_id"]].append(v)
    true={canonical(x["id"],y["id"]) for g in by.values() for x,y in combinations(g,2) if eligible(x,y)}
    npos=len(true);counts=Counter(r[i]["workflow_id"] for i,j in true)
    actual=lines(a.run/"judgments.jsonl")
    reports=[]
    for f in sorted(a.run.glob("checkpoint_*.json"),key=lambda x:int(x.stem.split("_")[1])):
        c=read(f);budget=c["budget"];judgments=actual[:budget]
        assert len(judgments)==budget==c["attempted_relations"]
        query={canonical(j["left"],j["right"]):j for j in judgments if eligible(r[j["left"]],r[j["right"]])}
        valid={p:v for p,v in query.items() if v["valid"]}
        positive={p for p,v in valid.items() if v["decision"]=="same"}
        tp=positive&true
        true_queried=set(query)&true
        pair_eval={"eligible_queried":len(query),"valid_eligible_queried":len(valid),"true_relations_queried":len(true_queried),
                   "true_query_coverage":len(true_queried)/npos,"positive_decisions":len(positive),
                   "TP":len(tp),"FP":len(positive-tp),"FN_on_queried_truth":len(true_queried-tp),
                   "precision":len(tp)/len(positive) if positive else None,
                   "recall_within_queried_truth":len(tp)/len(true_queried) if true_queried else None,
                   "recall_over_all_truth":len(tp)/npos,
                   "true_relations_abstained_or_invalid":sum(p in true and (not j["valid"] or j["decision"]=="uncertain") for p,j in query.items())}
        modes={}
        for name in ("constrained","complete_link","connected"):
            pred=read(a.run/f"prediction_{budget}_{name}.json");m=score(ref,pred)
            edges=set();pure=mixed=background=exact=0
            for g in pred["groups"]:
                ids=g["members"]
                if len(ids)<2:continue
                labels={r[i]["workflow_id"] for i in ids}
                if labels=={None}:background+=1
                elif len(labels)==1:
                    pure+=1;w=next(iter(labels))
                    if set(ids)=={x["id"] for x in by[w]}:exact+=1
                else:mixed+=1
                edges|={canonical(i,j) for i,j in combinations(ids,2) if eligible(r[i],r[j])}
            correct=edges&true;rec=Counter(r[i]["workflow_id"] for i,j in correct)
            assert len(correct)==m["TP"] and len(edges-correct)==m["FP"]
            per=[rec[w]/counts[w] for w in counts]
            largest=max(rec.values(),default=0)
            modes[name]={**m,"predicted_non_singleton_groups":pure+mixed+background,"pure_reference_groups":pure,
                         "mixed_groups":mixed,"background_only_groups":background,"exact_reference_groups":exact,
                         "reference_workflows_touched":len(rec),"fully_recovered_pair_relations":sum(rec[w]==counts[w] for w in counts),
                         "macro_workflow_recall":sum(per)/len(per),"median_workflow_recall":median(per),
                         "largest_workflow_share_of_true_pairs":largest/len(correct) if correct else None}
        reports.append({"checkpoint":c,"pair_semantic_classification":pair_eval,"grouping":modes})
    obj={"reference_workflows":len(by),"eligible_instances":len(r),"positive_pairs":npos,
         "eligible_pairs":pairs(list(r.values())),"checkpoints":reports,
         "qualification":"Model-assisted matching on recovered task summaries. Reference labels are read only for scoring."}
    (a.run/"evaluation_summary.json").write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    for r0 in reports:
        print(json.dumps({"budget":r0["checkpoint"]["budget"],"requests":r0["checkpoint"]["model_calls"],
                          "relation_judgment":r0["pair_semantic_classification"],
                          "grouping":{k:{f:v[f] for f in ("precision","recall","f1","macro_workflow_recall","exact_reference_groups","predicted_non_singleton_groups","reference_workflows_touched")} for k,v in r0["grouping"].items()}},ensure_ascii=False))
if __name__=="__main__":main()
