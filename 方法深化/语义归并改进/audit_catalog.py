"""Verify a completed M1 catalog, then compare its membership with frozen references.

The aggregate output contains no member IDs, source IDs or business text.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def group_digest(ids):
    return sha256(json.dumps(sorted(ids), ensure_ascii=False).encode()).hexdigest()


def rate(n, d):
    return n / d if d else None


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def check_card(card, members, instances, components):
    """Validate the serialized artifact against the group and pre-prediction inputs."""
    if card.get("library_status") != "candidate" or not all(nonempty(card.get(k)) for k in ("title", "goal")):
        return "missing_title_goal_or_candidate_status"
    for field in ("parameters", "conditions"):
        if not isinstance(card.get(field), list) or not all(map(nonempty, card[field])):
            return "invalid_parameters_or_conditions"
    sources = {instances[m]["session_id"] for m in members}
    if (not isinstance(card.get("source_ids"), list) or sorted(sources) != sorted(card["source_ids"])
            or len({components[s] for s in sources}) < 2):
        return "insufficient_or_unmatched_source_support"
    provenance = card.get("member_provenance")
    if not isinstance(provenance, list) or len(provenance) != len(members):
        return "incomplete_member_provenance"
    seen = set()
    for row in provenance:
        if not isinstance(row, dict):
            return "invalid_member_provenance"
        member = row.get("instance_id")
        if member not in members or member in seen:
            return "inconsistent_member_provenance"
        task = instances[member]
        if (row.get("source_id") != task["session_id"] or not task["turn_ids"]
                or row.get("task_turn_ids") != task["turn_ids"]):
            return "unmatched_source_or_turn_evidence"
        seen.add(member)
    steps = card.get("steps")
    if not isinstance(steps, list) or len(steps) < 2:
        return "insufficient_shared_steps"
    previous = dict.fromkeys(members, -1)
    for index, step in enumerate(steps, 1):
        if (not isinstance(step, dict) or step.get("id") != f"s{index}"
                or not all(nonempty(step.get(k)) for k in ("operation", "input", "output"))):
            return "incomplete_step_or_input_output"
        links = step.get("evidence")
        if not isinstance(links, list) or len(links) != len(members):
            return "incomplete_step_evidence"
        seen = set()
        for link in links:
            if not isinstance(link, dict):
                return "invalid_step_evidence"
            m = link.get("instance_id")
            if m not in members or m in seen:
                return "invalid_step_evidence"
            task = instances[m]
            operation = link.get("operation_index")
            if (type(operation) is not int or not previous[m] < operation < len(task["operations"])
                    or not nonempty(task["operations"][operation]) or link.get("source_id") != task["session_id"]):
                return "unordered_or_ungrounded_step"
            seen.add(m)
            previous[m] = operation
    return None


def score_membership(groups, reference):
    by_workflow = defaultdict(set)
    for member, row in reference.items():
        if row.get("workflow_id") is not None:
            by_workflow[row["workflow_id"]].add(member)
    pure = Counter()
    mixed = background = exact = 0
    for group in groups:
        require(group <= reference.keys(), "Frozen reference does not cover an input member")
        labels = {reference[m]["workflow_id"] for m in group}
        if labels == {None}:
            background += 1
        elif len(labels) == 1:
            workflow = next(iter(labels))
            pure[workflow] += 1
            exact += (group == by_workflow[workflow])
        else:
            mixed += 1
    n = len(groups)
    return {
        "structurally_qualified_cards": n,
        "reference_workflows": len(by_workflow),
        "pure_single_reference_cards": pure.total(),
        "pure_card_fraction_of_qualified": rate(pure.total(), n),
        "mixed_cards_including_reference_plus_background": mixed,
        "background_only_cards": background,
        "distinct_reference_workflows_with_a_pure_card": len(pure),
        "excess_pure_fragments_beyond_one_per_reference": pure.total() - len(pure),
        "reference_workflows_split_across_multiple_pure_cards": sum(k > 1 for k in pure.values()),
        "exact_membership_cards": exact,
    }


def historical_overlap(groups, instances, components, old):
    def pairs(sources):
        return {(a, b) for a, b in combinations(sorted(sources), 2) if components[a] != components[b]}
    prior = [frozenset(row["source_ids"]) for row in old]
    predicted = [frozenset(instances[m]["session_id"] for m in group) for group in groups]
    predicted_sets = set(predicted)
    old_pairs = [pairs(group) for group in prior]
    new_pairs = [pairs(group) for group in predicted]
    old_union, new_union = set().union(*old_pairs), set().union(*new_pairs)
    return {
        "historical_cards": len(prior),
        "historical_cards_with_cross_component_pair": sum(map(bool, old_pairs)),
        "historical_cards_with_a_source_pair_represented": sum(bool(s & new_union) for s in old_pairs),
        "qualified_cards_with_a_source_pair_in_a_historical_card": sum(bool(s & old_union) for s in new_pairs),
        "distinct_predicted_source_pairs": len(new_union),
        "source_pairs_shared_with_historical_catalog": len(old_union & new_union),
        "historical_cards_with_exact_source_set_and_cross_component_pair": sum(
            group in predicted_sets and bool(edges) for group, edges in zip(prior, old_pairs)
        ),
        "interpretation": "Source-set overlap only; it does not establish a workflow match.",
    }


def formal_memberships(catalog, qualified_by_card):
    """Rebuild each final route's membership solely from the archived candidate cards."""
    groups = []
    used = set()
    route_ids = set()
    for route in catalog["workflows"]:
        route_id = route["workflow_id"]
        require(nonempty(route_id) and route_id not in route_ids, "Invalid or duplicate final route ID")
        route_ids.add(route_id)
        card_ids = route["member_card_ids"]
        require(isinstance(card_ids, list) and card_ids and len(set(card_ids)) == len(card_ids),
                "Missing or duplicate candidate within a final route")
        require(not used.intersection(card_ids) and set(card_ids) <= qualified_by_card.keys(),
                "Candidate repeats across final routes or lacks a validated source group")
        groups.append(set().union(*(qualified_by_card[i] for i in card_ids)))
        used.update(card_ids)
    return groups, len(used)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=HERE / "catalog_run")
    cli.add_argument("--groups", type=Path, default=HERE / "hybrid_run/prediction_union.json")
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--sources", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--historical", type=Path, help="Optional source-level archive in ROUTES.json format")
    cli.add_argument("--formal", type=Path, help="Optional finalized, deduplicated route catalog")
    a = cli.parse_args()
    summary = read(a.run / "summary.json")
    ledger = read(a.run / "review_ledger.json")
    manifest = read(a.run / "manifest.json")
    for k, path in (("group_membership", a.groups), ("instances", a.input), ("sources", a.sources)):
        require(sha256(path.read_bytes()).hexdigest() == manifest["inputs"][k], "Frozen input hash mismatch")
    selected = ledger["selected"]
    require(len(set(selected)) == len(selected) == summary["selected"] == summary["completed"],
            "Incomplete or duplicate review records")
    instances = {r["id"]: r for r in read(a.input)["instances"]}
    components = {s["source_id"]: s["component_id"] for s in read(a.sources)["sources"]}
    raw_groups = [frozenset(g["members"]) for g in read(a.groups)["groups"]]
    grouped = {group_digest(g): g for g in raw_groups}
    require(len(set().union(*raw_groups)) == sum(map(len, raw_groups)), "Overlapping input groups")
    require(set(grouped) == set(selected) | set(ledger["held_before_query"]) | set(ledger["unselected"]),
            "Review ledger disagrees with predicted groups")
    catalog = read(a.run / "catalog.json")["workflows"]
    cards = {c["workflow_id"]: c for c in catalog}
    require(len(cards) == len(catalog) == summary["emitted_candidate_cards"], "Catalog count mismatch")
    qualified_by_card = {}
    invalid, statuses, seen = Counter(), Counter(), set()
    for key in selected:
        record = read(a.run / "records" / (key + ".json"))
        require(record.get("group_digest") == key, "Record membership digest mismatch")
        statuses[record["status"]] += 1
        if record["status"] != "card_emitted":
            require("card" not in record, "Unexpected catalog card in a deferred record")
            continue
        card = record["card"]
        card_id = card["workflow_id"]
        require(card_id == "C-" + key[:16] and cards.get(card_id) == card, "Emitted record differs from catalog")
        seen.add(card_id)
        problem = check_card(card, grouped[key], instances, components)
        if problem:
            invalid[problem] += 1
        else:
            qualified_by_card[card_id] = grouped[key]
    require(seen == cards.keys() and dict(statuses) == summary["statuses"], "Catalog/record totals differ")
    qualified = list(qualified_by_card.values())
    if a.formal:
        final_groups, used_count = formal_memberships(read(a.formal), qualified_by_card)
    # Reference labels and old route memberships are first read after the catalog is finalized.
    reference = {r["id"]: r for r in map(json.loads, a.reference.read_bytes().splitlines())
                 if r.get("eligible", True) and r["status"] == "observed"}
    result = {
        "predicted_groups": len(grouped), "reviewed_groups": len(selected), "status_counts": statuses,
        "emitted_cards": len(catalog), "eligibility_failures": invalid,
        "reference_membership": score_membership(qualified, reference),
        "qualification": "Structural evidence and membership checks; semantic correctness of step input/output requires separate review.",
    }
    if a.historical:
        historical = read(a.historical)["routes"]
        result["historical_source_overlap"] = historical_overlap(qualified, instances, components, historical)
    if a.formal:
        result["after_final_review_and_deduplication"] = {
            "distinct_final_routes": len(final_groups),
            "source_candidate_cards_in_final_routes": used_count,
            "additional_cards_absorbed_into_final_routes": used_count - len(final_groups),
            "candidate_cards_outside_final_routes": len(qualified) - used_count,
            "reference_membership_on_member_union": score_membership(final_groups, reference),
        }
        if a.historical:
            result["after_final_review_and_deduplication"]["historical_source_overlap"] = historical_overlap(
                final_groups, instances, components, historical
            )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
