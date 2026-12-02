"""Prepare local trace-backed group dossiers for workflow summarization (M1).

Uses no reference labels and makes no model calls. A verified source pointer is
evidence for an instance, not a claim that every operation or its I/O occurred.
Output contains local source identifiers and recovered task descriptions.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
from itertools import combinations
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
METHOD = HERE.parent
ROOT = METHOD.parent
PIPELINE_ROOT = ROOT
SEMANTIC = METHOD / "语义归并实测"
sys.path.insert(0, str(SEMANTIC))
from constrained_cluster import _alignment, _slot_structure

TOKEN_PATTERNS = {
    "percentage": r"(?<![\d.])\d+(?:\.\d+)?\s*[%％]",
    "period": r"(?<!\d)(?:19|20)\d{2}年(?:\d{1,2}月)?",
    "amount": r"(?<![\d.])\d+(?:\.\d+)?\s*(?:万元|亿元|元)",
}


def read(path):
    return json.loads(path.read_bytes())


def import_builder(path):
    spec = importlib.util.spec_from_file_location("native_workflow_builder", path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    return builder


def load_sessions(rows, sources, root):
    """Verify the original indexed bytes, retain only turns needed by the groups."""
    turns_by_source = defaultdict(set)
    for row in rows:
        turns_by_source[row["session_id"]].update(row["turn_ids"])
    result = {}
    for sid, wanted in turns_by_source.items():
        item = sources[sid]
        path = (root / item["source_path"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Source path escapes evidence root")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError(f"Source checksum mismatch for {sid}")
        data = json.loads(raw)
        if data["session_id"] != sid:
            raise ValueError("Source ID does not match index")
        turns = [t for t in data["messages"] if t["id"] in wanted]
        if len(turns) != len(wanted) or {t["id"] for t in turns} != wanted:
            raise ValueError(f"Unresolved or duplicate source turn in {sid}")
        result[sid] = {"id": sid, "component_id": item["component_id"], "turns": turns}
    return result


def observed_pairs(path):
    positive, negative = {}, set()
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("valid"):
            continue
        a, b = row["left"], row["right"]
        key = tuple(sorted((a, b)))
        if row["decision"] in {"different", "partial"}:
            negative.add(key)
        if row["decision"] == "same":
            alignment = row["alignment"]
            positive[key] = alignment if a < b else [[j, i] for i, j in alignment]
    return positive, negative


def recompute_slots(members, rows, positive, negative):
    """Group inputs that carry only membership receive an auditable step outline."""
    evidence = defaultdict(set)
    adjacency = defaultdict(set)
    repetitions = defaultdict(list)
    for task in members:
        ops = rows[task]["operations"]
        counts = Counter(ops)
        for index, op in enumerate(ops):
            if counts[op] == 1:
                repetitions[op].append((task, index))
    # Verbatim agreement supports a step match. Repeated occurrences within
    # one task are ambiguous and are excluded from these extra matches.
    for occurrences in repetitions.values():
        for (a, i), (b, j) in combinations(occurrences, 2):
            if (a, b) not in negative:
                evidence[a, b].add((i, j))
    for a, b in combinations(members, 2):
        if (a, b) in positive and (a, b) not in negative:
            match = _alignment(positive[a, b], len(rows[a]["operations"]), len(rows[b]["operations"]))
            if match is None:
                raise ValueError("Invalid stored alignment")
            evidence[a, b].update(match)
    for a, b in evidence:
        adjacency[a].add(b)
        adjacency[b].add(a)
    links = {pair: {"alignment": sorted(values)} for pair, values in evidence.items()}
    slots, conflict = _slot_structure(members, rows, links, adjacency)
    if conflict:
        return [], conflict
    steps = []
    for slot in slots["order"]:
        if slot not in slots["core"]:
            continue
        matches = slots["slots"][slot]
        task, index = matches[0]
        steps.append({"representative_step": rows[task]["operations"][index],
                      "step_references": [{"instance_id": t, "operation_index": i} for t, i in matches]})
    return steps, None


def outline_steps(slots, members, rows):
    steps = []
    for slot in slots:
        refs = slot["step_references"]
        witnessed = []
        for ref in refs:
            task, index = ref["instance_id"], ref["operation_index"]
            if task not in members or type(index) is not int or not 0 <= index < len(rows[task]["operations"]):
                raise ValueError("Operation witness outside group or source")
            witnessed.append(rows[task]["operations"][index])
        if len({rows[r["instance_id"]]["component_id"] for r in refs}) < 2:
            raise ValueError("Shared step lacks independent source support")
        candidates = {}
        for kind, pattern in TOKEN_PATTERNS.items():
            observations = [re.findall(pattern, op) for op in witnessed]
            values = sorted({v for vs in observations for v in vs})
            if len(values) > 1 and sum(bool(vs) for vs in observations) >= 2:
                candidates[kind] = values
        steps.append({"id": f"s{len(steps)+1}", "operation_witness_example": slot["representative_step"],
                      "input": None, "output": None, "observed_value_variants": candidates,
                      "operation_witnesses": refs})
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=PIPELINE_ROOT / "data/evolution")
    parser.add_argument("--builder", type=Path, default=PIPELINE_ROOT / "pipeline/build.py")
    parser.add_argument("--judgments", type=Path, required=True)
    args = parser.parse_args()
    builder = import_builder(args.builder)
    groups = read(args.prediction)["groups"]
    members = [task for group in groups for task in group["members"]]
    if len(members) != len(set(members)) or any(len(g["members"]) < 2 for g in groups):
        raise ValueError("Predictions must be disjoint groups with two or more members")
    source_index = {r["source_id"]: r for r in read(args.sources)["sources"]}
    rows = {r["id"]: dict(r, component_id=source_index[r["session_id"]]["component_id"])
            for r in read(args.instances)["instances"]}
    sessions = load_sessions((rows[t] for t in members), source_index, args.source_root)
    positive, negative = observed_pairs(args.judgments)
    dossiers = []
    counts = Counter(input_groups=len(groups), represented_tasks=len(members), verified_sources=len(sessions),
                     native_recurrence_gate_passed=0, with_shared_step_outline=0, with_internal_negative=0,
                     recurrence_and_outline_without_explicit_conflict=0, m1_workflows_produced=0)
    for group in groups:
        tasks = sorted(group["members"])
        support = [rows[t] for t in tasks]
        recurrence_reason = builder.support_status({"support": support}, sessions)
        issues = []
        if recurrence_reason:
            issues.append("insufficient_execution_recurrence")
        internal_negative = sum(pair in negative for pair in combinations(tasks, 2))
        if internal_negative:
            issues.append("contains_partial_or_different_judgments")
        if "proposed_core_steps" in group:
            slots = group["proposed_core_steps"]
        else:
            slots, conflict = recompute_slots(tasks, rows, positive, negative)
            if conflict:
                issues.append(conflict)
        steps = outline_steps(slots, set(tasks), rows)
        if not steps:
            issues.append("no_shared_step_outline")
        step_support = Counter(ref["instance_id"] for step in steps
                               for ref in step["operation_witnesses"])
        example = group.get("representative_instance") or min(tasks, key=lambda t: (-step_support[t], t))
        if example not in tasks:
            raise ValueError("Representative task outside the proposed group")
        ids = sorted({r["session_id"] for r in support})
        pointers = [{"session_id": sid, "source_path": source_index[sid]["source_path"],
                     "sha256": source_index[sid]["sha256"]} for sid in ids]
        counts["native_recurrence_gate_passed"] += int(recurrence_reason is None)
        counts["with_shared_step_outline"] += bool(steps)
        counts["with_internal_negative"] += bool(internal_negative)
        counts["recurrence_and_outline_without_explicit_conflict"] += not issues
        dossiers.append({"group_key": sha256(json.dumps(tasks).encode()).hexdigest()[:16],
                         "stage": "pre_M1_evidence", "members": tasks,
                         "representative_goal_instance": example, "representative_goal_example": rows[example]["goal"],
                         "instances": support, "local_trace_sources": pointers, "step_evidence": steps,
                         "internal_negative_pairs": internal_negative, "review_issues": issues})
    obj = {"summary": dict(counts), "groups": dossiers,
           "qualification": "Local inputs for M1. Input and output contracts require trace-grounded synthesis. Unmatched operations are unresolved, not established options."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf8")
    tmp.replace(args.out)
    print(json.dumps(obj["summary"]))


if __name__ == "__main__":
    main()
