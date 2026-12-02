"""Run the existing sparse grouping algorithm with zero model calls.

No reference labels or workflow membership are read during prediction.
The two lexical-only ablations are explicit alternative decision rules,
not the strict original algorithm and not parameter tuning.
"""
from pathlib import Path
from collections import Counter
from itertools import combinations
from hashlib import sha256
from time import perf_counter
import argparse,json,sys

HERE=Path(__file__).resolve().parent
METHOD=HERE.parent
ROOT=METHOD.parent
sys.path.insert(0,str(METHOD/"规模与执行诊断/路线"))
sys.path.insert(0,str(METHOD/"原型"))
from sparse_group import group_recovered,ranked_channel,neighbor_edges,expand_candidates
from workflow_merge import project_group,compile_group

def read(p):return json.loads(p.read_bytes())
def write(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")

# Specify without accessing the v2 grouping labels. The first ablation preserves
# the existing lexical thresholds; the second raises them a priori.
RULES={
    "lexical_relaxed":{"goal":.12,"ordered":.0,"coverage":2/3,"min_aligned":2},
    "lexical_conservative":{"goal":.35,"ordered":.25,"coverage":2/3,"min_aligned":2},
}

def load_inputs(path,source_index,data):
    payload=read(path)
    # Only provenance and source-component information; historical route fields unused.
    index={x["source_id"]:{k:x[k] for k in ("source_path","sha256","component_id")} for x in read(source_index)["sources"]}
    if any(set(x)-{"id","session_id","goal","operations","turn_ids"} for x in payload["instances"]):
        raise ValueError("Unexpected potentially label-bearing input instance fields")
    sessions=[]
    for sid in sorted({x["session_id"] for x in payload["instances"]}):
        item=index[sid];raw=(data/item["source_path"]).read_bytes()
        if sha256(raw).hexdigest()!=item["sha256"]:raise ValueError("Changed source "+sid)
        source=json.loads(raw)
        if source["session_id"]!=sid or source["leakage_component_id"]!=item["component_id"]:
            raise ValueError("Source identity mismatch "+sid)
        # Only IDs needed for native no-annotation citation-address validation.
        sessions.append({"id":sid,"component_id":item["component_id"],"split":"evolution",
                         "turns":[{"id":m["id"]} for m in source["messages"]]})
    return payload,sessions

def heuristic_group(keys,traces,comparisons,rule):
    def allowed(v):
        return (v["goal_score"]>=rule["goal"] and v["ordered_score"]>=rule["ordered"]
                and v["step_coverage"]>=rule["coverage"] and len(v["pairs"])>=rule["min_aligned"])
    accepted={pair for pair,v in comparisons.items() if allowed(v)}
    blocks={i:(i,) for i in range(len(keys))};owner=list(range(len(keys)));conflicts=0
    for i,j in sorted(accepted,key=lambda p:(-comparisons[p]["ordered_score"],p)):
        a,b=sorted((owner[i],owner[j]))
        if a==b or any(tuple(sorted((u,v))) not in accepted for u in blocks[a] for v in blocks[b]):
            continue
        joined=tuple(sorted(blocks[a]+blocks[b]))
        if project_group(traces,joined,comparisons)[3]:
            conflicts+=1;continue
        for u in blocks.pop(b):owner[u]=a
        blocks[a]=joined
    multi=[g for g in blocks.values() if len(g)>1]
    # Compile as unverified *heuristic* common step slots, never claim typed evidence.
    promoted={p:{**comparisons[p],"decision":"merge"} for p in accepted}
    compiled=[]
    for block in multi:
        c=compile_group(traces,block,promoted)
        compiled.append({"members":[keys[i] for i in block],
                         "common_steps":[{"observed_in_all":s["observed_in_all"],
                                         "representative":s["support"][0]["step"]} for s in c["steps"]],
                         "unmatched_count":len(c["unmatched_occurrences"]),"semantic_verification":False})
    return {"groups":[{"members":[keys[i] for i in block]} for block in multi],
            "compiled":compiled,"thresholds":rule,"accepted_candidate_edges":len(accepted),
            "group_correspondence_conflicts":conflicts,"singletons":sum(len(g)==1 for g in blocks.values())}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=METHOD/"复用工作流复核/归并输入.json")
    p.add_argument("--source-index",type=Path,default=METHOD/"完整归并基准/来源索引.json")
    p.add_argument("--data",type=Path,default=ROOT/"SG-WGRC/data/evolution")
    p.add_argument("--out",type=Path,default=HERE/"run_v1")
    p.add_argument("--k",type=int,default=16)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    start=perf_counter();payload,sessions=load_inputs(a.input,a.source_index,a.data)
    keys=[x["id"] for x in payload["instances"]];pos={x:i for i,x in enumerate(keys)}
    components={s["id"]:s["component_id"] for s in sessions}
    traces=[{"source_id":x["session_id"],"component_id":components[x["session_id"]],
             "goal":x["goal"],"steps":x["operations"]} for x in payload["instances"]]
    print(json.dumps({"stage":"input_verified","instances":len(keys),"sources":len(sessions)},ensure_ascii=False),flush=True)
    before=perf_counter();strict=group_recovered(payload,sessions,annotations=None,k=a.k)
    strict_time=perf_counter()-before
    comparisons={}
    for v in strict["pairs"]:
        i,j=pos[v["left_instance"]],pos[v["right_instance"]]
        comparisons[(i,j)]=v
    # Reconstruct lexical equal-budget comparison, without using reference labels.
    channels=[[t["goal"] for t in traces],[" ".join(t["steps"]) for t in traces]]
    comp=[t["component_id"] for t in traces]
    rank=[ranked_channel(c,comp,4*a.k)[0] for c in channels]
    base=set().union(*(neighbor_edges(r,a.k) for r in rank))
    equal=expand_candidates(base,rank,max(0,len(comparisons)-len(base)))
    expanded=set(comparisons)
    assert base<=expanded and len(equal)==len(expanded)
    def edgefile(name,edges):
        with (a.out/name).open("w",encoding="utf8") as f:
            for i,j in sorted(edges):f.write(json.dumps([keys[i],keys[j]],ensure_ascii=False)+"\n")
    edgefile("candidates_lexical.jsonl",base)
    edgefile("candidates_equal_budget_lexical.jsonl",equal)
    edgefile("candidates_expanded.jsonl",expanded)
    kept=[g for g in strict["groups"] if len(g["members"])>1]
    write(a.out/"prediction_native_strict.json",{"groups":kept,"compiled":strict["compiled"],
          "singleton_instances":sum(len(g["members"])==1 for g in strict["groups"])})
    print(json.dumps({"stage":"native_strict","seconds":strict_time,"retrieval":strict["retrieval"],
                      "non_singleton_groups":len(kept)},ensure_ascii=False),flush=True)
    results={}
    for name,rule in RULES.items():
        before=perf_counter();pred=heuristic_group(keys,traces,comparisons,rule)
        write(a.out/("prediction_"+name+".json"),pred)
        results[name]={"seconds":perf_counter()-before,"groups":len(pred["groups"]),
                       "accepted_candidate_edges":pred["accepted_candidate_edges"],
                       "group_correspondence_conflicts":pred["group_correspondence_conflicts"],
                       "thresholds":rule}
    write(a.out/"prediction_receipt.json",{"input_sha256":sha256(a.input.read_bytes()).hexdigest(),
          "source_index_sha256":sha256(a.source_index.read_bytes()).hexdigest(),
          "instances":len(keys),"sources":len(sessions),"model_calls":0,"native_strict_seconds":strict_time,
          "native_strict_retrieval":strict["retrieval"],"native_strict_groups":len(kept),
          "heuristics":results,"total_seconds":perf_counter()-start,
          "label_file_accessed":False,"qualification":"Zero-model grouping of pre-recovered task instances, not raw-session-to-workflow end-to-end."})
    # Compact score evidence only; no original message contents or template text.
    with (a.out/"pair_audit.jsonl").open("w",encoding="utf8") as f:
        for (i,j),v in comparisons.items():
            q={k:v[k] for k in ("decision","goal_score","ordered_score","step_coverage","missing_goal_contract","rules_unchecked","typed_pairs_confirmed")}
            f.write(json.dumps({"left":keys[i],"right":keys[j],**q,"aligned_steps":len(v["pairs"])},ensure_ascii=False,separators=(",",":"))+"\n")
    print(json.dumps({"stage":"complete","heuristics":results,"total_seconds":perf_counter()-start},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
