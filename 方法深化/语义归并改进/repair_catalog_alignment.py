"""A single explicit-row-label re-query for first-pass M1 alignment failures."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from getpass import getpass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import induce_catalog as m1

REPAIRABLE = {"nonmonotone_or_out_of_range_alignment", "incomplete_member_alignment"}
# Preserve the first pass's semantic criterion. Change only evidence serialization.
PROMPT = m1.SYSTEM.split("若每个成员", 1)[0] + """
若所有成员都支持同一交付目标和至少两个有业务意义的共同步骤，输出 {"decision":"accept","title":"业务名称","goal":"共同交付及验收目标","parameters":["可替换的输入项"],"conditions":[],"steps":[{"operation":"共同操作","input":"该步输入","output":"该步输出","evidence_labels":["逐字抄录相应操作的标签"]}]}。
每个成员的每一条观察操作都带有唯一的行标。每一共同步骤在 evidence_labels 放入每位成员恰好一个真实行标。行标自身标明所属成员，逐字抄录，无需换算数字。沿共同步骤的顺序，每位成员所选的行必须严格向后推进，不可重复或倒退。先核对每位成员能否完整支持抽取出的链条。无法满足所有成员时按上述格式 defer。不要产生多个路线、机构、人名、个案细节或原始标识。只输出 JSON。"""


def labeled_payload(members):
    clean, reason = m1.prepare(members, len(members), sys.maxsize)
    if reason:
        raise ValueError("Previously selected group has incomplete source evidence")
    public = json.loads(clean)
    lookup = {}
    for member_idx, member in enumerate(public):
        operations = []
        for step_idx, operation in enumerate(member["operations"]):
            label = f"M{member_idx+1:02d}S{step_idx+1:03d}"
            lookup[label] = (member_idx, step_idx)
            operations.append({"label": label, "operation": operation})
        member["operations"] = operations
    return json.dumps(public, ensure_ascii=False, separators=(",", ":")), lookup


def decode_labels(output, lookup, members):
    if isinstance(output, dict) and output.get("decision") == "accept":
        steps = output.get("steps")
        if not isinstance(steps, list):
            raise ValueError("invalid_steps")
        for step in steps:
            if not isinstance(step, dict):
                raise ValueError("invalid_step")
            evidence = step.get("evidence_labels")
            if not isinstance(evidence, list) or len(evidence) != len(members):
                raise ValueError("incomplete_labeled_alignment")
            indices = [None] * len(members)
            for label in evidence:
                if not isinstance(label, str) or label not in lookup:
                    raise ValueError("invented_evidence_label")
                member_idx, step_idx = lookup[label]
                if indices[member_idx] is not None:
                    raise ValueError("duplicate_member_label")
                indices[member_idx] = step_idx
            step["indices"] = indices
    return m1.validate(output, members)


def eligible(record):
    return record.get("status") == "invalid_response" and record.get("reason") in REPAIRABLE


def send_once(members, secret, timeout, model, endpoint):
    content, lookup = labeled_payload(members)
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": 3200, "stream": False,
                       "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": content}]},
                      ensure_ascii=False).encode()
    request = Request(endpoint, data=body, headers={"Content-Type":"application/json; charset=utf-8",
                      "Authorization":"Bearer " + secret}, method="POST")
    opener = build_opener(m1.NoRedirect())
    attempts = []
    for n in range(3):
        try:
            with opener.open(request, timeout=timeout) as response:
                attempts.append(response.status)
                raw = response.read(1_000_001)
            if len(raw) > 1_000_000:
                return {"status":"invalid_response","reason":"oversize_response","usage":{},"attempts":attempts}
            usage = {}
            try:
                envelope = json.loads(raw)
                if not isinstance(envelope, dict):
                    raise ValueError("invalid_http_object")
                usage = m1._usage(envelope)
                answer, finish = m1._reply_content(envelope)
                if finish == "length":
                    raise ValueError("output_truncated")
                answer = answer.strip()
                if answer.startswith("```json") and answer.endswith("```"):
                    answer = answer[7:-3].strip()
                result = decode_labels(json.loads(answer), lookup, members)
            except (ValueError, TypeError, KeyError) as exc:
                reason = "invalid_json" if isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)) else str(exc)[:120]
                result = {"status":"invalid_response","reason":reason}
            return dict(result, usage=usage, attempts=attempts)
        except HTTPError as exc:
            attempts.append(exc.code)
            # There has been no model response on HTTP 429. Only this case is retried.
            if exc.code != 429 or n == 2:
                break
            delay = exc.headers.get("Retry-After", "")
            time.sleep(min(int(delay), 30) if delay.isdigit() else 2 ** (n+1))
        except (URLError, OSError):
            if len(attempts) <= n:
                attempts.append("transport_error")
            break
    return {"status":"no_usable_response","attempts":attempts,"usage":{}}


def usage_stats(records):
    return {"http_attempts":sum(len(r["attempts"]) for r in records),
            "reported_tokens":sum(r["usage"].get("total_tokens") or 0 for r in records),
            "responses_reporting_usage":sum(r["usage"].get("total_tokens") is not None for r in records)}


def summed_usage(first, second):
    result = {}
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        values = [r["usage"][name] for r in (first, second) if r["usage"].get(name) is not None]
        result[name] = sum(values) if values else None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true")
    modes.add_argument("--execute", action="store_true")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE/"catalog_repair")
    parser.add_argument("--final", type=Path, default=HERE/"catalog_final")
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1,5), default=3)
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()
    roots = [p.resolve() for p in [args.run, args.out, args.final]]
    if len(set(roots)) != 3 or any(a in b.parents for a in roots for b in roots):
        parser.error("Choose separate primary, repair and final directories")
    primary = {p.stem: m1.read(p) for p in (args.run/"records").glob("*.json")}
    targets = sorted(k for k,r in primary.items() if eligible(r))
    print(json.dumps({"pass1_records_visible":len(primary),"eligible_alignment_requeries":len(targets)}), flush=True)
    if not args.execute:
        return
    args.out.mkdir(parents=True,exist_ok=True)
    # An OS-owned lock releases on crash, including when durable claims survive.
    with (args.out/"run.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, primary, targets)


def execute(args, primary, targets):
    summary, ledger = [m1.read(args.run/name) for name in ["summary.json","review_ledger.json"]]
    selected = ledger["selected"]
    if ledger["unselected"] or set(selected) != primary.keys() or summary["completed"] != len(primary):
        raise ValueError("Final first-pass all-group ledger required before execution")
    manifest = m1.read(args.run/"manifest.json")
    for key,path in [("group_membership",args.groups), ("instances",args.input), ("sources",args.sources)]:
        if sha256(path.read_bytes()).hexdigest() != manifest["inputs"][key]:
            raise ValueError("Primary input fingerprints changed")
    sources = {s["source_id"]:s["component_id"] for s in m1.read(args.sources)["sources"]}
    rows = {r["id"]:dict(r, component_id=sources[r["session_id"]]) for r in m1.read(args.input)["instances"]}
    groups = {m1.digest(g["members"]):[rows[i] for i in sorted(g["members"])] for g in m1.read(args.groups)["groups"]}
    args.out.mkdir(parents=True,exist_ok=True)
    records = args.out/"records"
    claims = args.out/"claims"
    for p in (records,claims):
        p.mkdir(exist_ok=True)
    model = os.environ.get("SEMANTIC_MODEL", "").strip()
    endpoint = m1._endpoint()
    endpoint_hash = sha256(endpoint.encode()).hexdigest()
    if not model or model != manifest.get("model") or endpoint_hash != manifest.get("endpoint_sha256"):
        raise ValueError("Set SEMANTIC_MODEL and SEMANTIC_MODEL_URL to match the authorized first-pass run")
    config = {"model":model, "endpoint_sha256":endpoint_hash,"inputs":manifest["inputs"],"method_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
              "primary_method_sha256":manifest["method_sha256"],"prompt_sha256":sha256(PROMPT.encode()).hexdigest(),
              "first_pass_record_hashes":{k:sha256((args.run/"records"/(k+".json")).read_bytes()).hexdigest()
                                           for k in selected}, "eligible_reasons":sorted(REPAIRABLE)}
    path = args.out/"manifest.json"
    if path.is_file() and m1.read(path) != config:
        raise ValueError("Repair inputs or method changed")
    m1.write(path,config)
    repaired = {k:m1.read(records/(k+".json")) for k in targets if (records/(k+".json")).is_file()}
    pending = [k for k in targets if k not in repaired]
    # A claim persists across process death, protecting the one-response budget.
    secret = ""
    if any(not (claims/k).exists() for k in pending):
        secret = os.environ.get("SEMANTIC_API_KEY")
        if not secret and sys.stdin.isatty():
            secret = getpass("Semantic API key (hidden): ").strip()
        if not secret:
            raise ValueError("Set SEMANTIC_API_KEY or use an interactive terminal for hidden input")
    def handle(k):
        try:
            (claims/k).touch(exist_ok=False)
        except FileExistsError:
            return {"group_digest":k,"status":"unconfirmed_after_interruption","attempts":[],"usage":{}}
        result = send_once(groups[k],secret,args.timeout,model,endpoint)
        result["group_digest"] = k
        if "card" in result:
            result["card"]["workflow_id"] = "C-"+k[:16]
        return result
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(handle,k):k for k in pending}
        for future in as_completed(tasks):
            k = tasks[future]
            repaired[k] = future.result()
            m1.write(records/(k+".json"),repaired[k])
            print(json.dumps({"completed_requeries":len(repaired),"eligible":len(targets),"status":repaired[k]["status"]}),flush=True)
    # Build a separate snapshot; keep all first-pass source files intact.
    finalrecords = args.final/"records"
    finalrecords.mkdir(parents=True,exist_ok=True)
    merged = dict(primary)
    for k, record in repaired.items():
        if record["status"] in ("card_emitted","model_deferred"):
            merged[k] = record
    costs = {"first_pass":usage_stats(list(primary.values())),"repair":usage_stats(list(repaired.values()))}
    costs["total"] = {key:sum(item[key] for item in costs.values()) for key in costs["first_pass"]}
    audit = {"eligible_requeries":len(targets),"first_pass_statuses":dict(Counter(r["status"] for r in primary.values())),
             "repair_statuses":dict(Counter(r["status"] for r in repaired.values())),
             "final_statuses":dict(Counter(r["status"] for r in merged.values())), "costs":costs}
    for k,record in merged.items():
        if k in repaired:
            prior = primary[k]; retry = repaired[k]
            both_attempts = prior["attempts"]+retry["attempts"]
            record = dict(record, attempts=both_attempts, usage=summed_usage(prior,retry),
                          repair_history={"first_status":prior["status"],"first_reason":prior["reason"],
                                          "repair_status":retry["status"],"repair_reason":retry.get("reason")})
        m1.write(finalrecords/(k+".json"),record)
    cards = [merged[k]["card"] for k in selected if "card" in merged[k]]
    final_summary = dict(summary,statuses=audit["final_statuses"],emitted_candidate_cards=len(cards),
                         attempts=costs["total"]["http_attempts"],reported_tokens=costs["total"]["reported_tokens"],
                         batches_reporting_usage=costs["total"]["responses_reporting_usage"],repair=audit)
    m1.write(args.final/"manifest.json",dict(manifest,repair_method_sha256=config["method_sha256"]))
    m1.write(args.final/"review_ledger.json",ledger)
    m1.write(args.final/"catalog.json",{"library_status":"candidate","workflows":cards})
    m1.write(args.final/"summary.json",final_summary)
    m1.write(args.out/"summary.json",audit)
    print(json.dumps(audit),flush=True)


if __name__=="__main__":
    main()
