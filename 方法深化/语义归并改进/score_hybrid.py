"""Evaluate completed offline hybrid predictions on the frozen reuse reference."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "语义归并实测"))
from score_query_graphs import summarize_groups
from score_semantic_experiment import eligible, lines, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE / "hybrid_run")
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    reference = {r["id"]: r for r in lines(args.reference) if r["status"] == "observed" and r.get("eligible", True)}
    members = defaultdict(set)
    for task, row in reference.items():
        if row.get("workflow_id") is not None:
            members[row["workflow_id"]].add(task)
    true_pairs = {
        workflow: [(a, b) for a, b in combinations(sorted(tasks), 2) if eligible(reference[a], reference[b])]
        for workflow, tasks in members.items()
    }
    report = {"reference_workflows": len(members), "eligible_tasks": len(reference),
              "eligible_true_pairs": sum(map(len, true_pairs.values())), "results": {}}
    for method in ("lexical", "union", "conflict_checked"):
        prediction = read(args.run / f"prediction_{method}.json")
        groups = [group["members"] for group in prediction["groups"]]
        all_members = [task for group in groups for task in group]
        if len(all_members) != len(set(all_members)) or any(len(group) < 2 for group in groups):
            raise ValueError(f"Invalid candidate partition in {method}")
        metrics = summarize_groups(prediction, reference, members, true_pairs)
        classes = [{reference[task].get("workflow_id") for task in group} for group in groups]
        metrics.update(candidate_groups=len(groups), assigned_tasks=len(all_members),
                       pure_reference_groups=sum(len(s) == 1 and None not in s for s in classes),
                       background_only_groups=sum(s == {None} for s in classes),
                       mixed_groups=sum(len(s) > 1 for s in classes),
                       rejected_join_attempts=prediction["rejected_join_attempts"])
        report["results"][method] = metrics
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    tmp = args.run / "evaluation_summary.tmp"
    tmp.write_text(output, encoding="utf8")
    tmp.replace(args.run / "evaluation_summary.json")
    print(output)


if __name__ == "__main__":
    main()
