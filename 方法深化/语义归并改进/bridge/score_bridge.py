"""Offline, paired evaluation of the extra cross-group semantic queries."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


HERE = Path(__file__).resolve().parent
METHOD = HERE.parents[1]
SEMANTIC = METHOD / "语义归并实测"
sys.path.insert(0, str(SEMANTIC))
from score_query_graphs import summarize_groups
from score_semantic_experiment import canonical, eligible, lines, read


def summarize_prediction(path, reference, members, truth_by_workflow):
    prediction = read(path)
    result = summarize_groups(prediction, reference, members, truth_by_workflow)
    groups = [g["members"] for g in prediction["groups"] if len(g["members"]) >= 2]
    result["candidate_groups"] = len(groups)
    implied_pairs = {
        canonical(u, v) for group in groups for u, v in combinations(group, 2)
        if eligible(reference[u], reference[v])
    }
    if len(implied_pairs) != result["TP"] + result["FP"]:
        raise ValueError("Implied eligible memberships disagree with the frozen scorer")
    return result, implied_pairs


def score_new_queries(rows, reference):
    seen = set()
    score = Counter({field: 0 for field in (
        "eligible", "excluded", "valid_same_correct", "valid_same_wrong",
        "valid_nonmatch_correct", "valid_nonmatch_wrong", "abstained_or_invalid",
    )})
    for row in rows:
        pair = canonical(row["left"], row["right"])
        if pair in seen or pair[0] == pair[1]:
            raise ValueError("Duplicate or self pair in bridge queries")
        seen.add(pair)
        left, right = (reference[task] for task in pair)
        if not eligible(left, right):
            score["excluded"] += 1
            continue
        score["eligible"] += 1
        decision = row["decision"]
        if not row["valid"] or decision == "uncertain":
            score["abstained_or_invalid"] += 1
        elif decision in ("same", "different", "partial"):
            same_workflow = left["workflow_id"] is not None and left["workflow_id"] == right["workflow_id"]
            same_prediction = decision == "same"
            prefix = "valid_same" if same_prediction else "valid_nonmatch"
            suffix = "correct" if same_prediction == same_workflow else "wrong"
            score[f"{prefix}_{suffix}"] += 1
        else:
            raise ValueError("Unrecognized valid decision")
    return {"queried": len(rows), **score,
            "correct_binary_decisions": score["valid_same_correct"] + score["valid_nonmatch_correct"]}


def score_group_pairs(plan, baseline, prediction, rows, reference):
    assignments = {task: number for number, group in enumerate(prediction["groups"]) for task in group["members"]}
    old_groups = {frozenset(group["members"]) for group in baseline["groups"] if len(group["members"]) >= 2}

    def intact(members):
        group_ids = {assignments.get(task) for task in members}
        return bool(members) and None not in group_ids and len(group_ids) == 1

    outcomes = Counter()
    for group in old_groups:
        actual_groups = {assignments[task] for task in group if task in assignments}
        if intact(group):
            outcomes["retained_intact"] += 1
        elif len(actual_groups) >= 2:
            outcomes["split_across_multiple_new_groups"] += 1
        else:
            outcomes["disrupted_by_unassigned_members_only"] += 1
    decisions = {canonical(r["left"], r["right"]): r["decision"] if r["valid"] else "invalid" for r in rows}
    by_decision = defaultdict(Counter)
    matched_old_groups = 0
    for item in plan["group_pairs"]:
        left, right = frozenset(item["left_members"]), frozenset(item["right_members"])
        if not left or not right or not left.isdisjoint(right):
            raise ValueError("Bridge plan must describe two disjoint, nonempty groups")
        matched_old_groups += int(left in old_groups and right in old_groups)
        q = item.get("query")
        decision = decisions.get(canonical(*q), "unobserved") if q else "unqueried"
        category = by_decision[decision]
        category["target_group_pairs"] += 1
        both = left | right
        workflow_ids = {reference[task]["workflow_id"] for task in both}
        coherent = len(workflow_ids) == 1 and None not in workflow_ids
        category["all_members_share_one_reference_workflow"] += int(coherent)
        joined = intact(both)
        category["all_members_joined_in_one_new_group"] += int(joined)
        category["joined_and_share_one_reference_workflow"] += int(joined and coherent)
    return {
        "planned_group_pairs": len(plan["group_pairs"]),
        "pairs_with_both_sides_equal_to_frozen_groups": matched_old_groups,
        "by_supplementary_verdict": dict(by_decision),
        "old_group_membership_after_reclustering": {
            key: outcomes[key] for key in (
                "retained_intact", "split_across_multiple_new_groups", "disrupted_by_unassigned_members_only"
            )
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--prediction", type=Path, default=HERE / "run/prediction_bridge.json")
    parser.add_argument("--judgments", type=Path, help="Extra judgments only. Defaults to judgments.jsonl beside the prediction if present.")
    parser.add_argument("--plan", type=Path, help="Optional frozen bridge plan. Defaults to plan.json beside the prediction if present.")
    args = parser.parse_args()
    reference = {r["id"]: r for r in lines(args.reference) if r["status"] == "observed" and r.get("eligible", True)}
    members = defaultdict(set)
    for task, row in reference.items():
        if row["workflow_id"] is not None:
            members[row["workflow_id"]].add(task)
    truth_by_workflow = {
        w: [pair for pair in combinations(sorted(tasks), 2) if eligible(reference[pair[0]], reference[pair[1]])]
        for w, tasks in members.items()
    }
    truth = set().union(*truth_by_workflow.values())
    old, old_pairs = summarize_prediction(args.baseline, reference, members, truth_by_workflow)
    new, new_pairs = summarize_prediction(args.prediction, reference, members, truth_by_workflow)
    added = new_pairs - old_pairs
    removed = old_pairs - new_pairs
    changes = {
        "added_TP": len(added & truth), "removed_TP": len(removed & truth),
        "added_FP": len(added - truth), "removed_FP": len(removed - truth),
    }
    for metric in ("TP", "FP"):
        delta = new[metric] - old[metric]
        if delta != changes[f"added_{metric}"] - changes[f"removed_{metric}"]:
            raise ValueError("Paired differences disagree with aggregate scores")
        changes[f"net_{metric}"] = delta
        changes[f"relative_{metric}_change_pct"] = 100 * delta / old[metric] if old[metric] else None
    judgments = args.judgments or args.prediction.with_name("judgments.jsonl")
    use_adjacent_queries = args.prediction.resolve() != args.baseline.resolve() and judgments.is_file()
    rows = lines(judgments) if args.judgments or use_adjacent_queries else None
    query_report = score_new_queries(rows, reference) if rows is not None else None
    plan = args.plan or args.prediction.with_name("plan.json")
    group_pair_report = None
    if args.plan or plan.is_file():
        group_pair_report = score_group_pairs(read(plan), read(args.baseline), read(args.prediction), rows or [], reference)
    print(json.dumps({
        "reference_workflows": len(members), "reference_positive_pairs": len(truth),
        "baseline": old, "supplemented": new, "membership_pair_changes": changes,
        "additional_query_binary_evaluation": query_report,
        "targeted_group_pair_evaluation": group_pair_report,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
