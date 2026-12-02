"""Combine frozen lexical and semantic evidence without reference labels."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SEMANTIC = HERE.parent / "语义归并实测"
sys.path.insert(0, str(SEMANTIC))
from summarize_query_checkpoints import lexical_match


def read_rows(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def pair(row):
    left, right = row["left"], row["right"]
    if left == right:
        raise ValueError("Self edge")
    return tuple(sorted((left, right)))


def write_json(path, data):
    serialized = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf8") != serialized:
        raise FileExistsError(f"Different artifact already present: {path.name}; use a fresh --out.")
    pending = path.with_suffix(".tmp")
    pending.write_text(serialized, encoding="utf8")
    pending.replace(path)


def group_edges(ordered, negative):
    """The owner map points directly to a live group; join smaller into larger."""
    nodes = {node for edge in ordered for node in edge}
    owner = {node: node for node in nodes}
    members = {node: {node} for node in nodes}
    forbidden = defaultdict(set)
    for left, right in negative:
        forbidden[left].add(right)
        forbidden[right].add(left)
    rejected = 0
    for left, right in ordered:
        keep, drop = owner[left], owner[right]
        if keep == drop:
            continue
        if len(members[keep]) < len(members[drop]):
            keep, drop = drop, keep
        if any(not forbidden[node].isdisjoint(members[keep]) for node in members[drop]):
            rejected += 1
            continue
        for node in members[drop]:
            owner[node] = keep
        members[keep].update(members.pop(drop))

    if any(left in owner and owner[left] == owner.get(right) for left, right in negative):
        raise RuntimeError("A known conflict survived in the output partition")
    groups = sorted(sorted(group) for group in members.values() if len(group) > 1)
    return {"groups": [{"members": group} for group in groups],
            "positive_edges": len(ordered), "rejected_join_attempts": rejected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edges", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--judgments", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "hybrid_run")
    args = parser.parse_args()
    rows = read_rows(args.edges)
    audit = {pair(row): row for row in rows}
    decisions = read_rows(args.judgments)
    decision_map = {pair(row): row for row in decisions}
    if len(audit) != len(rows) or len(decision_map) != len(decisions):
        raise ValueError("Duplicate candidate or semantic judgment")
    if not decision_map.keys() <= audit.keys():
        raise ValueError("Semantic judgment outside the candidate graph")
    rule = json.loads(args.thresholds.read_bytes())["heuristics"]["lexical_relaxed"]["thresholds"]
    lexical = {key for key, row in audit.items() if lexical_match(row, rule)}
    same = {key for key, row in decision_map.items() if row["valid"] and row["decision"] == "same"}
    different = {key for key, row in decision_map.items() if row["valid"] and row["decision"] in ("different", "partial")}

    def priority(key):
        row = audit[key]
        tier = 0 if key in lexical and key in same else (1 if key in lexical else 2)
        semantic_steps = len(decision_map[key]["alignment"]) if key in same else 0
        aligned = max(row["aligned_steps"], semantic_steps)
        return tier, -aligned, -row["ordered_score"], -row["goal_score"], key

    ordered = sorted(lexical | same, key=priority)
    args.out.mkdir(parents=True, exist_ok=True)
    methods = {
        "lexical": ([key for key in ordered if key in lexical], set()),
        "union": (ordered, set()),
        "conflict_checked": (ordered, different),
    }
    manifest = {
        "input_hashes": {name: sha256(path.read_bytes()).hexdigest() for name, path in
                         (("edges", args.edges), ("threshold_receipt", args.thresholds), ("judgments", args.judgments))},
        "candidate_edges": len(audit), "judgments": len(decision_map), "lexical_positive_edges": len(lexical),
        "semantic_positive_edges": len(same), "shared_positive_edges": len(lexical & same),
        "semantic_conflicts": len(different), "thresholds": rule, "new_model_calls": 0,
    }
    for name, (links, conflicts) in methods.items():
        result = group_edges(links, conflicts)
        write_json(args.out / f"prediction_{name}.json", result)
        print(name, "groups", len(result["groups"]), "rejected joins", result["rejected_join_attempts"])
    write_json(args.out / "prediction_manifest.json", manifest)


if __name__ == "__main__":
    main()
