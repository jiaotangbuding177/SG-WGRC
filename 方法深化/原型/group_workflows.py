"""Partition SG-WGRC recovered instances using source-grounded operation contracts."""
import argparse
import json
from pathlib import Path

from workflow_merge import StepSpace, compile_group, dependencies, group, step_text


EXECUTION_ROLES = {"assistant", "agent", "tool", "toolresult", "tool_result", "function"}


def unique_index(rows, label):
    index = {}
    for row in rows:
        key = row["id"]
        if not isinstance(key, str) or not key or key in index:
            raise ValueError(f"Missing or duplicate {label} id: {key!r}")
        index[key] = row
    return index


def string_list(values, field):
    if not isinstance(values, list) or not values or not all(isinstance(v, str) and v.strip() for v in values):
        raise ValueError(f"Expected a non-empty list of strings for {field}")
    return values


def grounded_trace(instance, session, annotation):
    sid = instance["session_id"]
    if session.get("split", "evolution") != "evolution":
        raise ValueError(f"Expected evolution session {sid}")
    turns = unique_index(session["turns"], "turn")
    cited = set(string_list(instance["turn_ids"], "turn_ids"))
    if cited - turns.keys():
        raise ValueError(f"Instance {instance['id']} cites unknown turns")
    operations = string_list(instance["operations"], "operations")
    trace = {"source_id": sid, "component_id": session.get("component_id"),
             "goal": instance["goal"], "steps": operations, "require_goal_contract": True, "require_rule_check": True}
    if annotation is None:
        return trace
    if annotation["session_id"] != sid or not isinstance(annotation["type_vocabulary"], str) or not annotation["type_vocabulary"].strip():
        raise ValueError(f"Inconsistent source or missing coding vocabulary for {instance['id']}")
    if [s["operation"] for s in annotation["steps"]] != operations:
        raise ValueError(f"Annotation differs from recovered operations of {instance['id']}")

    def witnesses(refs, *, execution=False):
        if not isinstance(refs, list) or not refs:
            raise ValueError(f"Missing evidence in {instance['id']}")
        result = []
        for ref in refs:
            tid, quote = ref["turn_id"], ref["quote"]
            if tid not in cited or not isinstance(quote, str) or not quote.strip() or quote not in turns[tid]["content"]:
                raise ValueError(f"Quote is absent from a cited source turn: {sid}/{tid}")
            role = str(turns[tid]["role"]).casefold()
            if execution and role not in EXECUTION_ROLES:
                raise ValueError(f"Step cites a request without execution evidence: {sid}/{tid}")
            result.append({"source_id": sid, "turn_id": tid, "role": role, "quote": quote})
        return result

    steps = []
    for s in annotation["steps"]:
        if not isinstance(s["operation_id"], str) or not s["operation_id"].strip():
            raise ValueError("Missing operation code")
        if not isinstance(s.get("required", True), bool):
            raise ValueError("required must be boolean")
        steps.append({"id": s["id"], "operation": s["operation"], "operation_id": s["operation_id"],
                      "input_types": string_list(s["input_types"], "input_types"),
                      "output_types": string_list(s["output_types"], "output_types"),
                      "depends_on": s.get("depends_on", []), "required": s.get("required", True),
                      "evidence": witnesses(s["evidence"], execution=True)})
    rules = []
    for rule in annotation.get("decision_rules", []):
        if rule["kind"] != "exclusive_basis" or not all(isinstance(rule[k], str) and rule[k].strip()
                                                       for k in ("slot", "scope", "basis")):
            raise ValueError("An exclusive decision basis requires a slot, scope and basis")
        rules.append({**rule, "evidence": witnesses(rule["evidence"])})
    no_exclusive_basis = []
    if "no_exclusive_basis_evidence" in annotation:
        if rules:
            raise ValueError("Exclusive rules and evidence of their absence cannot both be declared")
        no_exclusive_basis = witnesses(annotation["no_exclusive_basis_evidence"])
    dependencies(steps)
    contract = annotation.get("goal_contract", {})
    if contract:
        if not all(isinstance(contract[k], str) and contract[k].strip() for k in ("purpose_id", "deliverable_id")):
            raise ValueError("A goal contract requires a purpose and primary deliverable")
        contract = {**contract, "evidence": witnesses(contract["evidence"])}
    for field in ("dependencies_complete", "trace_order_verified"):
        if not isinstance(annotation.get(field, False), bool):
            raise ValueError(f"{field} must be boolean")
    if annotation.get("trace_order_verified"):
        turn_order = {tid: i for i, tid in enumerate(turns)}
        previous = (-1, -1)
        for step in steps:
            positions = [(turn_order[r["turn_id"]], turns[r["turn_id"]]["content"].index(r["quote"]))
                         for r in step["evidence"]]
            following = [pos for pos in positions if pos > previous]
            if not following:
                raise ValueError(f"No advancing source witness for declared order of {sid}/{step['id']}")
            previous = min(following)
    trace.update(steps=steps, type_vocabulary=annotation["type_vocabulary"],
                 rule_vocabulary=annotation.get("rule_vocabulary"), goal_contract=contract, decision_rules=rules,
                 rules_checked=bool(rules or no_exclusive_basis),
                 no_exclusive_basis_evidence=no_exclusive_basis,
                 dependencies_complete=annotation.get("dependencies_complete", False),
                 trace_order_verified=annotation.get("trace_order_verified", False))
    return trace


def group_recovered(payload, sessions, annotations=None):
    """Use with organize's group-stage payload. Extra keys carry the decision audit."""
    sources = unique_index(sessions, "session")
    instances = unique_index(payload["instances"], "instance")
    annotations = {} if annotations is None else annotations
    if annotations.keys() - instances.keys():
        raise ValueError("Annotation supplied for an unknown instance")
    traces = []
    for key, instance in instances.items():
        if key in annotations and "merge_annotation" in instance:
            raise ValueError(f"Two annotations for {key}")
        annotation = annotations.get(key, instance.get("merge_annotation"))
        traces.append(grounded_trace(instance, sources[instance["session_id"]], annotation))
    space = StepSpace([t["goal"] for t in traces] + [step_text(s) for t in traces for s in t["steps"]])
    conflicts = []
    blocks, comparisons = group(traces, space, group_conflicts=conflicts)
    keys = list(instances)
    return {"groups": [{"members": [keys[i] for i in block]} for block in blocks],
            "group_conflicts": [{"members": [keys[i] for i in block], "reason": reason}
                                for block, reason in conflicts],
            "pairs": [{"left_instance": keys[i], "right_instance": keys[j], **decision}
                      for (i, j), decision in comparisons.items()],
            "compiled": [{"members": [keys[i] for i in block], **compile_group(traces, block, comparisons)}
                         for block in blocks if len(block) > 1]}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("request", type=Path, help="JSON with instances, optionally sessions and annotations")
    cli.add_argument("--sessions", type=Path, help="SG-WGRC evolution sessions JSONL")
    cli.add_argument("--annotations", type=Path, help="JSON mapping native instance IDs to source codings")
    cli.add_argument("--out", type=Path, help="Write the full decision and evidence audit to JSON")
    args = cli.parse_args()
    request = read_json(args.request)
    sessions = ([json.loads(line) for line in args.sessions.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
                if args.sessions else request["sessions"])
    annotations = read_json(args.annotations) if args.annotations else request.get("annotations")
    result = json.dumps(group_recovered(request, sessions, annotations), ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)
