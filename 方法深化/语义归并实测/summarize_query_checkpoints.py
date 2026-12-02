"""Print matched-query metrics for completed checkpoints of a semantic run."""

import argparse
import json
import sys
from itertools import islice
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # Also support python -I.
from compare_same_queries import METHOD, key, lines


def read(path):
    return json.loads(path.read_bytes())


def classification(positive, truth):
    tp = len(positive & truth)
    fp = len(positive) - tp
    fn = len(truth) - tp
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": tp / len(positive) if positive else None,
        "recall": tp / len(truth) if truth else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if positive or truth else None,
    }


def lexical_match(edge, thresholds):
    return (
        edge["goal_score"] >= thresholds["goal"]
        and edge["ordered_score"] >= thresholds["ordered"]
        and edge["step_coverage"] >= thresholds["coverage"]
        and edge["aligned_steps"] >= thresholds["min_aligned"]
    )


def summarize(checkpoint, rows, labels, audit, heuristics):
    budget = checkpoint["budget"]
    valid = sum(row["valid"] for row in rows)
    if len(rows) != budget or checkpoint["attempted_relations"] != budget:
        raise ValueError(f"Judgment count disagrees with checkpoint {budget}")
    if valid != checkpoint["valid_relations"]:
        raise ValueError(f"Valid judgment count disagrees with checkpoint {budget}")

    query = {}
    for row in rows:
        pair = key(row["left"], row["right"])
        left, right = labels[pair[0]], labels[pair[1]]
        same_material = left.get("case_family_id") and left["case_family_id"] == right.get("case_family_id")
        if left["component_id"] != right["component_id"] and not same_material:
            query[pair] = row
    truth = {
        (a, b) for a, b in query
        if labels[a]["workflow_id"] is not None
        and labels[a]["workflow_id"] == labels[b]["workflow_id"]
    }
    semantic = {pair for pair, row in query.items() if row["valid"] and row["decision"] == "same"}
    invalid_eligible = sum(not row["valid"] for row in query.values())
    return {
        "budget": budget,
        "invalid_relations": budget - valid,
        "invalid_rate": (budget - valid) / budget,
        "eligible_relations": len(query),
        "invalid_eligible_relations": invalid_eligible,
        "eligible_invalid_rate": invalid_eligible / len(query) if query else None,
        "true_relations": len(truth),
        "model": classification(semantic, truth),
        "lexical": {
            name: classification(
                {pair for pair in query if lexical_match(audit[pair], heuristic["thresholds"])},
                truth,
            )
            for name, heuristic in heuristics.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE / "run_active_clean_v2")
    lexical_run = METHOD / "工作流归并实测/run_v1"
    parser.add_argument(
        "--reference", type=Path, default=METHOD / "复用工作流复核/reference_labels.jsonl",
        help="Reference task labels in JSONL format.",
    )
    parser.add_argument(
        "--edges", type=Path, default=lexical_run / "pair_audit.jsonl",
        help="Candidate pairs and lexical features in JSONL format.",
    )
    parser.add_argument(
        "--heuristics", type=Path, default=lexical_run / "prediction_receipt.json",
        help="JSON prediction receipt containing heuristics and their thresholds.",
    )
    args = parser.parse_args()
    run = args.run
    checkpoints = []
    for budget in read(run / "configuration.json")["budgets"]:
        path = run / f"checkpoint_{budget}.json"
        if path.is_file():
            checkpoint = read(path)
            if checkpoint["budget"] != budget:
                raise ValueError(f"Checkpoint filename disagrees with budget {budget}")
            checkpoints.append(checkpoint)
    if not checkpoints:
        print("[]")
        return

    last_budget = max(c["budget"] for c in checkpoints)
    with (run / "judgments.jsonl").open(encoding="utf8") as stream:
        rows = [json.loads(line) for line in islice(stream, last_budget)]
    if len({key(row["left"], row["right"]) for row in rows}) != len(rows):
        raise ValueError("Duplicate candidate pair in checkpoint judgments")
    labels = {
        row["id"]: row for row in lines(args.reference)
        if row["status"] == "observed" and row.get("eligible")
    }
    audit = {key(row["left"], row["right"]): row for row in lines(args.edges)}
    heuristics = read(args.heuristics)["heuristics"]
    reports = [summarize(c, rows[:c["budget"]], labels, audit, heuristics) for c in checkpoints]
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
