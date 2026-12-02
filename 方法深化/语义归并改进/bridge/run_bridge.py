"""Ask one additional independent member pair for each frozen, single-bridge group pair.

The default mode prepares the plan offline. --live calls the same semantic
client and replays the unchanged grouping algorithm with the additional rows.
Each completed batch is an atomic checkpoint. The experiment reads no labels.
"""
import argparse
from collections import Counter
from getpass import getpass
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SEMANTIC = HERE.parents[1] / "语义归并实测"
sys.path.insert(0, str(SEMANTIC))
from constrained_cluster import _alignment, cluster
from run_semantic_experiment import (
    as_pair, canonical, lines, load_inputs,
    model_calls_from, read, sanitize, usage_from, write,
)
from semantic_client import judge_batch


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def member_sets(pred):
    return {tuple(sorted(g["members"])) for g in pred["groups"]}


def matching_steps_supported(row, instances):
    a, b = (instances[row[key]] for key in ("left", "right"))
    na, nb = len(a["operations"]), len(b["operations"])
    aligned = _alignment(row.get("alignment"), na, nb)
    return (row["valid"] and row["decision"] == "same" and aligned
            and a["component_id"] != b["component_id"] and len(aligned) * 2 >= max(na, nb))


def core_support(group):
    hits = Counter()
    for step in group["proposed_core_steps"]:
        hits.update({r["instance_id"] for r in step["step_references"]})
    total = max(1, len(group["proposed_core_steps"]))
    return {member: hits[member] / total for member in group["members"]}


def make_plan(pred, base_rows, instances, scores):
    lookup = {canonical(j["left"], j["right"]): j for j in base_rows}
    accepted = {p for p, j in lookup.items() if matching_steps_supported(j, instances)}
    support = {tuple(g["members"]): core_support(g) for g in pred["groups"]}
    plans = []
    for check in pred["pending_group_checks"]:
        if check["reason"] != "single_bridge_between_established_groups":
            continue
        left, right = tuple(sorted(check["left_members"])), tuple(sorted(check["right_members"]))
        original = [(u, v) for u in left for v in right if canonical(u, v) in accepted]
        if len(original) != 1:
            raise ValueError("Frozen group pair must have exactly one valid supporting edge")
        old_l, old_r = original[0]
        old_sources = {instances[i]["component_id"] for i in original[0]}
        record = {"left_members": left, "right_members": right, "existing_bridge": original[0]}
        candidates = []
        for u in left:
            for v in right:
                edge = canonical(u, v)
                cu, cv = instances[u]["component_id"], instances[v]["component_id"]
                if u == old_l or v == old_r or cu == cv or edge in lookup:
                    continue
                # Prefer source independence, then members representing the core steps
                # of both existing groups. Use the frozen lexical score only to break ties.
                independent = len({cu, cv} - old_sources)
                a, b = support[left][u], support[right][v]
                s = scores.get(edge, {})
                lexical = (s.get("goal_score", 0) + s.get("ordered_score", 0)) / 2
                candidates.append(((-independent, -min(a, b), -(a+b), -lexical, edge), edge))
        if candidates:
            key, pair = min(candidates)
            record.update(query=pair, new_source_components=-key[0], in_frozen_candidate_graph=pair in scores)
        else:
            record.update(query=None, reason="no_unqueried_independent_member_pair")
        plans.append(record)
    return sorted(plans, key=lambda p: (p["left_members"], p["right_members"]))


def normalize_answer(pairs, response):
    by_id = {j["id"]: j for j in response.get("judgments", []) if "id" in j}
    rows = []
    for i, (u, v) in enumerate(pairs, 1):
        j = by_id.get(f"p{i:02d}", {})
        valid = (j.get("validation_status") == "valid"
                 and j.get("decision") in {"same", "partial", "different", "uncertain"})
        rows.append({
            "left": u, "right": v, "valid": valid,
            "decision": j["decision"] if valid else "uncertain",
            "alignment": j.get("alignment", []) if valid else [],
            "reason": sanitize(j.get("reason", "")) if valid else "missing_or_invalid_response",
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", type=Path, required=True, help="Frozen 2,000-pair run produced by the public semantic scripts")
    parser.add_argument("--input", type=Path, required=True, help="Recovered and authorized task summaries")
    parser.add_argument("--source-index", type=Path, required=True)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "run")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    conf = read(args.base_run / "configuration.json")
    for path, expected in [(args.input, conf["input_sha256"]), (args.source_index, conf["source_index_sha256"]),
                           (args.edges, conf["candidate_sha256"])] + [
                               (SEMANTIC / n, h) for n, h in conf["method_sha256"].items()]:
        if digest(path) != expected:
            raise ValueError(f"Frozen input or method changed: {path.name}")
    pred_path = args.base_run / "prediction_2000_constrained.json"
    row_path = args.base_run / "judgments.jsonl"
    frozen = read(pred_path)
    base_rows = lines(row_path)
    if len(base_rows) != 2000 or len({canonical(j["left"], j["right"]) for j in base_rows}) != 2000:
        raise ValueError("Expected exactly 2,000 unique frozen queries")
    instances, edges = load_inputs(args.input, args.source_index, args.edges)
    ids = {x["id"]: x for x in instances}
    scores = {canonical(e["left"], e["right"]): e for e in edges}
    valid_base = [j for j in base_rows if j["valid"]]
    rerun = cluster(instances, valid_base, candidate_scores=scores)
    if member_sets(rerun) != member_sets(frozen) or rerun["diagnostics"] != frozen["diagnostics"]:
        raise ValueError("The baseline does not reproduce")
    plans = make_plan(frozen, base_rows, ids, scores)
    pairs = [tuple(p["query"]) for p in plans if p["query"]]
    if len(plans) != frozen["diagnostics"]["current_merge_deferrals"].get("single_bridge_between_established_groups", 0) or len(pairs) != len(set(pairs)):
        raise ValueError("Group-pair inventory disagrees with the baseline")
    model = conf["model"]
    if args.live and (model != os.environ.get("SEMANTIC_MODEL") or not os.environ.get("SEMANTIC_MODEL_URL")):
        raise ValueError("Configure the authorized model endpoint and the same model as the frozen run")
    config = {"prediction_sha256": digest(pred_path), "base_judgments_sha256": digest(row_path),
              "method_sha256": digest(Path(__file__)), "model": model, "batch_size": 6,
              "reference_labels_accessed": False, "group_pairs": plans}
    # Round-trip tuples to the on-disk list representation.
    config = json.loads(json.dumps(config))
    plan_file = args.out / "plan.json"
    if plan_file.exists() and read(plan_file) != config:
        raise ValueError("Plan changed: use a new output directory")
    write(plan_file, config)
    print(json.dumps({"deferred_group_pairs": len(plans), "new_queries": len(pairs),
                      "all_four_components_distinct": sum(p.get("new_source_components") == 2 for p in plans),
                      "in_frozen_candidate_graph": sum(bool(p.get("in_frozen_candidate_graph")) for p in plans)},
                     ensure_ascii=False), flush=True)
    if not args.live:
        return
    key = None
    all_rows, receipts = [], []
    for start in range(0, len(pairs), config["batch_size"]):
        chosen = pairs[start:start+config["batch_size"]]
        path = args.out / f"batch_{start:03d}.json"
        if not path.exists():
            if key is None:
                key = os.environ.get("SEMANTIC_API_KEY")
                if not key:
                    if not sys.stdin.isatty():
                        raise ValueError("Set SEMANTIC_API_KEY or use an interactive terminal for hidden input")
                    key = getpass("Semantic API key (hidden): ").strip()
                if not key:
                    raise ValueError("Empty key")
            payload = [as_pair({"left": u, "right": v}, ids, i) for i, (u, v) in enumerate(chosen)]
            response = judge_batch(payload, key, base_url=os.environ["SEMANTIC_MODEL_URL"], model=model, timeout=120)
            rows = normalize_answer(chosen, response)
            receipt = {"requested": len(rows), "valid": sum(row["valid"] for row in rows),
                       "http_status": response.get("http_status"), "attempts": response.get("attempts", []),
                       "model_calls": model_calls_from(response), "usage": usage_from(response),
                       "responses_received": response.get("responses_received"),
                       "requests_without_reported_usage": response.get("requests_without_reported_usage", 0)}
            write(path, {"judgments": rows, "receipt": receipt})
        package = read(path)
        if [(j["left"], j["right"]) for j in package["judgments"]] != chosen:
            raise ValueError("Batch disagrees with frozen plan")
        all_rows.extend(package["judgments"])
        receipts.append(package["receipt"])
        print(json.dumps({"saved_queries": len(all_rows), "batch_status": receipts[-1]["http_status"]}), flush=True)
    result = cluster(instances, valid_base + [j for j in all_rows if j["valid"]], candidate_scores=scores)
    # The batch packets are the durable source of truth; flat files are regenerated on resume.
    tmp = args.out / "judgments.jsonl.tmp"
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in all_rows), encoding="utf8")
    tmp.replace(args.out / "judgments.jsonl")
    write(args.out / "receipts.json", receipts)
    write(args.out / "prediction_bridge.json", result)
    print(json.dumps({"completed": len(all_rows), "valid": sum(j["valid"] for j in all_rows),
                      "predicted_groups": len(result["groups"])}), flush=True)


if __name__ == "__main__":
    main()

