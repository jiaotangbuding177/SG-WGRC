"""Offline grouping diagnostics on identical queried edges. Prints one JSON per completed budget.

The reference-only connected components describe what correct labels on the
selected graph would recover. Their scores are not model predictions.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations, islice
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_semantic_experiment import naive_group
from score_semantic_experiment import canonical, eligible, lines, read, score
from summarize_query_checkpoints import lexical_match


BASELINE = HERE.parent / "工作流归并实测" / "run_v1"
REFERENCE = HERE.parent / "复用工作流复核" / "reference_labels.jsonl"


def summarize_groups(prediction, reference, members, true_pairs):
    metrics = score(list(reference.values()), prediction)
    groups = [frozenset(group["members"]) for group in prediction["groups"]]
    group_of = {task: index for index, group in enumerate(groups) for task in group}
    recovered = Counter()
    for workflow, pairs in true_pairs.items():
        recovered[workflow] = sum(
            u in group_of and group_of[u] == group_of.get(v) for u, v in pairs
        )
    assert sum(recovered.values()) == metrics["TP"]
    known = {frozenset(group) for group in members.values()}
    recall = [recovered[key] / len(pairs) for key, pairs in true_pairs.items() if pairs]
    return {
        **{key: metrics[key] for key in ("TP", "FP", "FN", "precision", "recall", "f1")},
        "macro_workflow_recall": sum(recall) / len(recall) if recall else None,
        "workflows_with_correct_pair": sum(count > 0 for count in recovered.values()),
        "exact_workflows": len(set(groups) & known),
        "predicted_groups_by_size": dict(sorted(Counter(map(len, groups)).items())),
    }


def constraint_counts(diagnostics):
    # Export only counts for known reason codes, never per-task evidence.
    fields = ("validated_positive_edges", "positive_edges_retained_inside_groups", "unassigned_instances")
    result = {key: int(diagnostics[key]) for key in fields}
    for name, allowed in {
        "rejected_observations": ("unknown_or_self_pair", "same_or_unknown_source_component",
                                  "invalid_positive_alignment", "contradictory_semantic_judgment",
                                  "conflicting_positive_alignments", "insufficient_positive_alignment_coverage"),
        "current_merge_deferrals": ("explicit_negative_or_partial", "single_bridge_between_established_groups",
                                    "shared_core_not_supported", "duplicate_step_slot",
                                    "contradictory_operation_order", "no_joint_cross_component_core"),
    }.items():
        counts = diagnostics[name]
        result[name] = {reason: int(counts[reason]) for reason in allowed if reason in counts}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE / "run_active_clean_v2")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--edges", type=Path, default=BASELINE / "pair_audit.jsonl")
    parser.add_argument("--heuristics", type=Path, default=BASELINE / "prediction_receipt.json")
    args = parser.parse_args()
    reference = {r["id"]: r for r in lines(args.reference) if r["status"] == "observed" and r.get("eligible", True)}
    members = defaultdict(set)
    for task, row in reference.items():
        if row.get("workflow_id") is not None:
            members[row["workflow_id"]].add(task)
    true_pairs = {
        w: [pair for pair in combinations(sorted(tasks), 2) if eligible(reference[pair[0]], reference[pair[1]])]
        for w, tasks in members.items()
    }
    positive_pairs = set().union(*true_pairs.values())
    audit = {canonical(x["left"], x["right"]): x for x in lines(args.edges)}
    rules = read(args.heuristics)["heuristics"]
    checkpoints = sorted(args.run.glob("checkpoint_*.json"), key=lambda f: int(f.stem.split("_")[-1]))
    for path in checkpoints:
        checkpoint = read(path)
        n = checkpoint["budget"]
        with (args.run / "judgments.jsonl").open(encoding="utf8") as stream:
            judgments = [json.loads(line) for line in islice(stream, n)]
        queried = {canonical(x["left"], x["right"]) for x in judgments}
        if len(queried) != n or checkpoint["attempted_relations"] != n:
            raise ValueError(f"Judgments do not match completed checkpoint {n}")
        positive = {
            canonical(x["left"], x["right"]) for x in judgments if x["valid"] and x["decision"] == "same"
        }
        # Same-family edges may connect graph nodes. Evaluation excludes these
        # pairs only when counting TP/FP, as in the frozen evaluator.
        reference_edges = {
            (u, v) for u, v in queried
            if reference[u].get("workflow_id") is not None and reference[u]["workflow_id"] == reference[v]["workflow_id"]
        }

        def connected_metrics(edges):
            links = ({"left": u, "right": v, "decision": "same"} for u, v in sorted(edges))
            groups = naive_group(reference.values(), list(links))
            return summarize_groups(groups, reference, members, true_pairs)

        constrained = read(args.run / f"prediction_{n}_constrained.json")
        model = connected_metrics(positive)
        saved = read(args.run / f"prediction_{n}_connected.json")
        assert model == summarize_groups(saved, reference, members, true_pairs)
        nodes = {task for pair in queried for task in pair}
        print(json.dumps({
            "budget": n,
            "distinct_tasks_queried": len(nodes),
            "reference_workflows_with_queried_member": sum(bool(nodes & group) for group in members.values()),
            "reference_positive_pairs": len(positive_pairs),
            "reference_positive_pairs_directly_queried": len(queried & positive_pairs),
            "reference_positive_pairs_labeled_same": len(positive & positive_pairs),
            "offline_correct_labels_on_query_graph": connected_metrics(reference_edges),
            "offline_correct_same_edges_only": connected_metrics(reference_edges & positive),
            "model_connected": model,
            "lexical_connected": {
                name: connected_metrics(k for k in queried if lexical_match(audit[k], h["thresholds"]))
                for name, h in rules.items()
            },
            "model_constrained": summarize_groups(constrained, reference, members, true_pairs),
            "constraint_diagnostics": constraint_counts(constrained["diagnostics"]),
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
