"""Budgeted semantic judgments over the fixed, label-free workflow graph.

Prediction never reads reference labels, case-family labels, or known K.
The model receives only sanitized recovered task goals/operation sequences,
not original conversation text, source IDs, or evidence pointers.
Configure SEMANTIC_MODEL_URL, SEMANTIC_MODEL, and SEMANTIC_API_KEY.
Optionally configure SEMANTIC_REDACTION_TERMS_FILE with a private JSON array
of additional literal business terms to mask before model submission.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,as_completed
from functools import lru_cache
from getpass import getpass
from hashlib import sha256
from itertools import combinations
import json,os,re,sys,time
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
METHOD=HERE.parent
INPUT=METHOD/"复用工作流复核/归并输入.json"
INDEX=METHOD/"完整归并基准/来源索引.json"
EDGES=METHOD/"工作流归并实测/run_v1/pair_audit.jsonl"
def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(l) for l in p.read_text("utf8").splitlines() if l.strip()] if p.exists() else []
def write(p,o):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(o,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    tmp.replace(p)
def append(p,o):
    with p.open("a",encoding="utf8") as f:
        f.write(json.dumps(o,ensure_ascii=False,separators=(",",":"))+"\n");f.flush()

PATTERNS=[
    (r"(?i)\b(?:sk-|ghp_|github_pat_|AKIA)[A-Za-z0-9_-]{15,}","[凭据]"),
    (r"(?i)\b(?:bearer\s+|api[_ -]?key\s*[:=]\s*)[A-Za-z0-9_.-]{12,}","[凭据]"),
    (r"(?i)[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}","[邮箱]"),
    (r"https?://[^\s，。；、）)]+","[链接]"),
    (r"(?<!\d)(?:\+86[- ]?)?1[3-9]\d{9}(?!\d)","[电话]"),
    (r"(?<!\d)\d{17}[\dXx](?!\d)","[证件]"),
    (r"(?i)\b[A-F0-9]{32,64}\b","[标识]"),
    (r"(?i)(?:conv_|fc_)[a-f0-9]{8,}","[来源标识]"),
    (r"(?i)[A-Z]:\\[^\s，。；、）)]+","[路径]"),
    (r"/workspace/[^\s，。；、）)]+","[文件路径]"),
    (r"用户\s*\d+","[用户]"),
]

@lru_cache(maxsize=8)
def private_redaction_pattern(terms_file):
    """Compile the optional local-only vocabulary; never expose its contents."""
    if not terms_file:return None
    try:
        terms=json.loads(Path(terms_file).read_bytes())
        if not isinstance(terms,list) or any(not isinstance(x,str) or not x.strip() for x in terms):
            raise ValueError
    except (OSError,ValueError,UnicodeError,TypeError):
        raise ValueError("Private redaction terms must be a JSON array of nonempty literal strings") from None
    terms=sorted(set(terms),key=lambda x:(-len(x),x))
    return re.compile("|".join(re.escape(x) for x in terms),re.IGNORECASE) if terms else None

def sanitize(s):
    for pat,value in PATTERNS:s=re.sub(pat,value,s)
    private=private_redaction_pattern(os.environ.get("SEMANTIC_REDACTION_TERMS_FILE"))
    if private:s=private.sub("[业务主体]",s)
    # Ensure the model sees only short abstract task descriptions.
    return s[:800]
def load_inputs(input_path,index_path,edges_path):
    rows=read(input_path)["instances"]
    info={r["source_id"]:r["component_id"] for r in read(index_path)["sources"]}
    assert all(set(x)=={"id","session_id","goal","operations","turn_ids"} for x in rows)
    instances=[{"id":x["id"],"session_id":x["session_id"],"component_id":info[x["session_id"]],
                "goal":sanitize(x["goal"]),"operations":[sanitize(o) for o in x["operations"]]} for x in rows]
    ids={x["id"] for x in instances}
    edges=lines(edges_path)
    assert len(ids)==len(instances) and all(e["left"] in ids and e["right"] in ids for e in edges)
    return instances,edges
def as_pair(edge,by_id,i):
    a,b=by_id[edge["left"]],by_id[edge["right"]]
    return {"id":f"p{i+1:02d}","left":{"goal":a["goal"],"operations":a["operations"]},
            "right":{"goal":b["goal"],"operations":b["operations"]}}
def canonical(a,b):return tuple(sorted((a,b)))

def naive_group(instances,judgments,complete=False):
    """Same semantic decisions, no new model calls. Comparator for clustering."""
    ids=[x["id"] for x in instances];owner={i:i for i in ids};groups={i:{i} for i in ids}
    pos={canonical(x["left"],x["right"]) for x in judgments if x.get("decision")=="same" and x.get("valid",True)}
    # Stable sort, not reference-dependent. Favor greater observed alignment coverage.
    alignment={canonical(x["left"],x["right"]):len(x.get("alignment",[])) for x in judgments}
    for u,v in sorted(pos,key=lambda p:(-alignment.get(p,0),p)):
        a,b=owner[u],owner[v]
        if a==b:continue
        if complete and any(canonical(i,j) not in pos for i in groups[a] for j in groups[b]):continue
        keep,drop=sorted((a,b));moving=groups.pop(drop)
        for i in moving:owner[i]=keep
        groups[keep].update(moving)
    return {"groups":[{"members":sorted(g)} for g in sorted(groups.values(),key=lambda x:min(x)) if len(g)>1],
            "method":"complete_link" if complete else "positive_components"}

def model_calls_from(r):
    return r.get("model_calls",r.get("requests",1))
def usage_from(r):
    u=r.get("usage") or {}
    return {k:u.get(k) for k in ("prompt_tokens","completion_tokens","total_tokens")}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=INPUT);p.add_argument("--source-index",type=Path,default=INDEX)
    p.add_argument("--edges",type=Path,default=EDGES);p.add_argument("--out",type=Path,default=HERE/"run_active_v1")
    p.add_argument("--budgets",default="96,500,1000,2000");p.add_argument("--mode",choices=["active","rank"],default="active")
    p.add_argument("--batch",type=int,default=8);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--wave",type=int,default=48);p.add_argument("--timeout",type=float,default=90)
    p.add_argument("--stop-after",type=int,help="Stop after this configured checkpoint, retaining all recorded judgments.")
    p.add_argument("--model",default=os.environ.get("SEMANTIC_MODEL"))
    p.add_argument("--base-url",default=os.environ.get("SEMANTIC_MODEL_URL"))
    args=p.parse_args()
    from semantic_client import judge_batch,_endpoint
    from query_schedule import select_edges
    from constrained_cluster import cluster
    if not args.model:p.error("Configure SEMANTIC_MODEL explicitly")
    if not args.base_url:p.error("Configure SEMANTIC_MODEL_URL explicitly")
    _endpoint(args.base_url)
    budgets=[int(x) for x in args.budgets.split(",")]
    if budgets!=sorted(set(budgets)) or min(budgets)<1:raise ValueError("Budgets must be increasing positive integers")
    if not 1<=args.batch<=20 or not 1<=args.workers<=8:raise ValueError("Invalid batch/worker count")
    args.out.mkdir(parents=True,exist_ok=True)
    receipt={"input_sha256":sha256(args.input.read_bytes()).hexdigest(),"source_index_sha256":sha256(args.source_index.read_bytes()).hexdigest(),
             "candidate_sha256":sha256(args.edges.read_bytes()).hexdigest(),"mode":args.mode,"model":args.model,
             "budgets":budgets,"batch":args.batch,"wave":args.wave,"workers":args.workers,
             "python_isolated":bool(sys.flags.isolated),"python_site_disabled":bool(sys.flags.no_site),
             "method_sha256":{n:sha256((HERE/n).read_bytes()).hexdigest() for n in
                 ("run_semantic_experiment.py","semantic_client.py","query_schedule.py","constrained_cluster.py")},
             "reference_labels_accessed":False,"input_scope":"Sanitized recovered goals and ordered operations; no raw conversation transferred."}
    cfg=args.out/"configuration.json"
    if cfg.exists() and read(cfg)!=receipt:raise ValueError("Run configuration changed; use a fresh output directory")
    write(cfg,receipt)
    instances,edges=load_inputs(args.input,args.source_index,args.edges)
    by_id={x["id"]:x for x in instances};scores={canonical(e["left"],e["right"]):e for e in edges}
    key=os.environ.get("SEMANTIC_API_KEY")
    if not key:
        if sys.stdin.isatty():key=getpass("Semantic API key (hidden): ").strip()
        else:
            print("Semantic API key (private stdin; not logged):",flush=True)
            key=sys.stdin.readline().strip()
    if not key:raise ValueError("Missing API key")
    results=args.out/"judgments.jsonl";requests=args.out/"request_receipts.jsonl"
    judgments=lines(results);reqs=lines(requests)
    seen={canonical(j["left"],j["right"]) for j in judgments}
    if len(seen)!=len(judgments):raise ValueError("Duplicate prior relation")
    began=time.perf_counter()
    print(json.dumps({"stage":"start","instances":len(instances),"candidate_edges":len(edges),
                      "resume_relations":len(judgments),"budgets":budgets,"model":args.model},ensure_ascii=False),flush=True)
    def run_batch(batch,batch_no):
        pairlist=[as_pair(e,by_id,i) for i,e in enumerate(batch)]
        try:
            response=judge_batch(pairlist,key,base_url=args.base_url,model=args.model,timeout=args.timeout)
        except Exception as exc:
            # No exception string (could contain sensitive request data).
            response={"judgments":[],"error_type":type(exc).__name__,"model_calls":0,"usage":{}}
        # Retain only model output judgments and aggregate request metadata; never key.
        returned={r["id"]:r for r in response.get("judgments",[]) if isinstance(r,dict) and isinstance(r.get("id"),str)}
        js=[]
        for i,e in enumerate(batch):
            qid=pairlist[i]["id"];v=returned.get(qid,{})
            decision=v.get("decision")
            if decision not in {"same","different","partial","uncertain"} or v.get("validation_status")!="valid":
                decision="uncertain";valid=False
            else:valid=True
            js.append({"left":e["left"],"right":e["right"],"decision":decision,
                       "alignment":v.get("alignment",[]) if valid else [],
                       "reason":sanitize(str(v.get("reason",""))) if valid else "missing_or_invalid_response",
                       "valid":valid,"batch":batch_no})
        meta={"batch":batch_no,"relations_requested":len(batch),"relations_valid":sum(x["valid"] for x in js),
              "model_calls":model_calls_from(response),"usage":usage_from(response),
              "latency_seconds":response.get("seconds",response.get("latency_seconds")),
              "error_type":sanitize(response.get("error_type",response.get("error"))) if isinstance(response.get("error_type",response.get("error")),str) else None,
              "http_status":response.get("http_status"),"model":response.get("model_returned") or args.model,
              "responses_received":response.get("responses_received",0),
              "requests_without_reported_usage":response.get("requests_without_reported_usage",0),
              "finish_reason":response.get("finish_reason"),"attempts":response.get("attempts",[]),
              "errors":response.get("errors",[]),"validation":response.get("validation",{})}
        # Only classifications and metadata enter the persisted record.
        return js,meta
    for budget in budgets:
        if len(judgments)>budget:continue
        while len(judgments)<budget:
            want=min(args.wave,budget-len(judgments))
            # The scheduler can use observed decisions, never reference labels.
            select=select_edges(instances,edges,judgments,want,mode=args.mode)
            if len(select)!=want:raise ValueError("Scheduler could not fill requested budget")
            assert all(canonical(e["left"],e["right"]) not in seen for e in select)
            assert len({canonical(e["left"],e["right"]) for e in select})==len(select)
            batches=[select[i:i+args.batch] for i in range(0,len(select),args.batch)]
            next_batch=max((x["batch"] for x in reqs),default=0)+1
            append(args.out/"wave_schedule.jsonl",{"planned_batches":[{"batch":next_batch+i,
                "pairs":[[e["left"],e["right"]] for e in b]} for i,b in enumerate(batches)]})
            valid_wave=0
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                todo={pool.submit(run_batch,b,next_batch+i):i for i,b in enumerate(batches)}
                for f in as_completed(todo):
                    # Persist each completed request and its decisions before waiting
                    # for the rest of this wave; order of receipt is recorded.
                    js,meta=f.result();append(requests,meta);reqs.append(meta)
                    for j in js:
                        assert canonical(j["left"],j["right"]) not in seen
                        append(results,j);judgments.append(j);seen.add(canonical(j["left"],j["right"]))
                        valid_wave+=j["valid"]
                    print(json.dumps({"stage":"batch","batch":meta["batch"],"completed_relations":len(judgments),
                                      "valid_in_batch":meta["relations_valid"],"http_status":meta["http_status"],
                                      "calls":meta["model_calls"]},ensure_ascii=False),flush=True)
            print(json.dumps({"stage":"wave","attempted_relations":len(judgments),
                 "valid":sum(j["valid"] for j in judgments),"model_calls":sum(q["model_calls"] for q in reqs),
                 "decisions":dict(Counter(j["decision"] for j in judgments if j["valid"])),
                 "elapsed_seconds":round(time.perf_counter()-began,1)},ensure_ascii=False),flush=True)
            if valid_wave==0:
                print(json.dumps({"stage":"halt","reason":"No valid judgments in wave; check endpoint or response schema."}),flush=True)
                return
        valid=[j for j in judgments if j["valid"]]
        semantic=cluster(instances,valid,candidate_scores=scores)
        strict=naive_group(instances,valid,complete=True)
        connected=naive_group(instances,valid,complete=False)
        write(args.out/f"prediction_{budget}_constrained.json",semantic)
        write(args.out/f"prediction_{budget}_complete_link.json",strict)
        write(args.out/f"prediction_{budget}_connected.json",connected)
        tok={k:sum(q["usage"][k] for q in reqs if isinstance(q["usage"].get(k),(int,float))) for k in ("prompt_tokens","completion_tokens","total_tokens")}
        record={"budget":budget,"attempted_relations":len(judgments),"valid_relations":len(valid),
                 "decision_counts":dict(Counter(j["decision"] for j in valid)),
                 "model_calls":sum(q["model_calls"] for q in reqs),"usage_totals_observed":tok,
                 "requests_with_usage":sum(isinstance(q["usage"].get("total_tokens"),(int,float)) for q in reqs),
                 "requests_without_reported_usage":sum(q.get("requests_without_reported_usage",0) for q in reqs),
                 "requests_recorded":len(reqs),"seconds_this_process":time.perf_counter()-began,
                 "predicted_groups":{k:len(v["groups"]) for k,v in {"constrained":semantic,"complete_link":strict,"connected":connected}.items()}}
        write(args.out/f"checkpoint_{budget}.json",record)
        print(json.dumps({"stage":"checkpoint",**record},ensure_ascii=False),flush=True)
        if args.stop_after==budget:return
if __name__=="__main__":main()
