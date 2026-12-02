"""Generic paired scoring, regression checks, cost checks and exact patch-subset selection.

All case data are caller-provided. The public module contains no archived case,
source identifier, receipt bytes or private replay configuration.
"""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def paired_scores(trial, retest=False):
    prefix = "retest-" if retest else ""
    assignment = read(trial / (prefix + "assignment.json"))
    scores = read(trial / "quality" / ("retest_scores.json" if retest else "blind_scores.json"))
    rubric_path = trial / "quality/rubric.json"
    if digest(rubric_path) != scores["rubric_sha256"]:
        raise ValueError("Rubric version mismatch")
    rubric = read(rubric_path)
    rubrics = rubric["frozen_tasks"]
    matrix = {}
    seen = set()
    for result in scores["scores"]:
        task, label = result["task_id"], result["label"]
        if (task, label) in seen:
            raise ValueError(f"{task}: duplicate blind result")
        seen.add((task, label))
        mapping = assignment[f"{task}/{label}"]
        arm = mapping["arm"]
        if arm not in ("direct", "retested" if retest else "assisted"):
            raise ValueError(f"{task}: unexpected trial arm")
        artifact = trial / arm / task / "outputs/review.md"
        blind = trial / (prefix + "blind") / task / (label + ".md")
        if len({digest(artifact), digest(blind), mapping["sha256"], result["sha256"]}) != 1:
            raise ValueError(f"{task}: evaluated file differs from executed file")
        expected = {x["id"]: x["weight"] for x in rubrics[task]["criteria"]}
        observed = {x["id"]: x["weight"] for x in result["items"]}
        if expected != observed or len(expected) != len(result["items"]):
            raise ValueError(f"{task}: rubric items or weights changed")
        if sum(x["points"] for x in result["items"]) != result["total"]:
            raise ValueError(f"{task}: item total mismatch")
        for item in result["items"]:
            rating = item["rating"]
            if (type(rating) not in (int, float) or rating not in rubric["ratings"] or
                    item["points"] != item["weight"] * rating):
                raise ValueError(f"{task}: invalid rating")
            row = matrix.setdefault((task, item["id"]), {})
            key = "direct" if arm == "direct" else "skill"
            if key in row:
                raise ValueError(f"{task}: duplicate arm")
            row[key] = item["points"]
    expected_keys = {(task, item["id"]) for task, body in rubrics.items() for item in body["criteria"]}
    if set(matrix) != expected_keys or any(set(v) != {"skill", "direct"} for v in matrix.values()):
        raise ValueError("Missing a protected task, criterion or trial arm")
    return matrix


def paired_items(trial, retest=False):
    """Paired differences for callers analyzing one frozen round."""
    return {k: v["skill"] - v["direct"] for k, v in paired_scores(trial, retest).items()}


def compare_rounds(before, after):
    if before.keys() != after.keys():
        raise ValueError("Expected the same tasks and rubric items")
    moved = [f"{t}/{i}" for t, i in sorted(before)
             if before[t, i]["direct"] != after[t, i]["direct"]]
    if moved:
        return {"status": "pending", "reason": "direct_score_changed",
                "changed_direct_items": moved, "all_items_accept": False, "trigger_only_accept": False}
    deltas = [{k: v["skill"] - v["direct"] for k, v in scores.items()} for scores in (before, after)]
    return check_transition(*deltas)


def check_transition(old, new):
    if old.keys() != new.keys():
        raise ValueError("Expected the same tasks and rubric items")
    losses = {k for k in old if old[k] < 0}
    repaired = {k for k in losses if new[k] >= 0}
    regressions = {k for k in old if new[k] < min(0, old[k])}
    label = lambda keys: [f"{t}/{i}" for t, i in sorted(keys)]
    return {
        "task_item_pairs": len(old), "initial_deficits": label(losses),
        "closed_deficits": label(repaired), "new_or_deeper_deficits": label(regressions),
        "changed_items": [{"task": t, "item": i, "initial_skill_minus_direct": old[t, i],
                           "retest_skill_minus_direct": new[t, i]} for t, i in sorted(old)
                          if old[t, i] != new[t, i]],
        "trigger_only_accept": bool(losses) and repaired == losses,
        "all_items_accept": bool(losses) and repaired == losses and not regressions,
    }


def assess_cost(pairs):
    """Use native all-attempt measurements only. Contributions identify trials to inspect."""
    rows = []
    for pair in pairs:
        direct, assisted = pair["direct"], pair["skill"]
        for receipt in (direct, assisted):
            if not (receipt.get("usage_complete") is True and
                    all(type(receipt.get(k)) is int and receipt[k] >= 0 for k in ("calls", "tokens"))
                    and receipt["calls"] > 0):
                return {"status": "unmeasured", "totals": None, "positive_cost_contributors": []}
        rows.append({"task": pair["task_id"], **{k: assisted[k] - direct[k] for k in ("tokens", "calls")}})
    if not rows:
        return {"status": "unmeasured", "totals": None, "positive_cost_contributors": []}
    totals = {k: sum(r[k] for r in rows) for k in ("tokens", "calls")}
    contributors = {k: sorted((r for r in rows if r[k] > 0), key=lambda r: -r[k])
                    for k in totals if totals[k] >= 0}
    status = "both_lower" if all(v < 0 for v in totals.values()) else "inspect_cost_traces"
    return {"status": status, "totals": totals, "positive_cost_contributors": contributors}


def minimal_passing_subsets(changes, validate):
    """Enumerate every subset of up to 12 proposed changes; validate against protected checks.

    validate(selected) returns a mapping of named boolean checks. An unresolved
    check never counts as a pass. The result reports the inclusion-minimal passing sets.
    """
    changes = tuple(changes)
    if len(changes) != len(set(changes)) or len(changes) > 12:
        raise ValueError("Use at most 12 uniquely named changes for exact enumeration")
    trials, minima = [], []
    for size in range(len(changes) + 1):
        for selected in combinations(changes, size):
            checks = validate(selected)
            if not isinstance(checks, dict) or not checks or not any(checks):
                raise ValueError("A candidate requires named protected checks")
            passed = all(v is True for v in checks.values())
            trial = {"changes": list(selected), "checks": checks, "passed": passed}
            trials.append(trial)
            if passed and not any(set(m) < set(selected) for m in minima):
                minima.append(list(selected))
    return {"tested_subsets": trials, "inclusion_minimal_passing_subsets": minima}


def demo():
    """Constructed, non-enterprise example; not an empirical business result."""
    prior = {("demo", "criterion"): {"direct": 5, "skill": 2}}
    retest = {("demo", "criterion"): {"direct": 5, "skill": 5}}
    patch = minimal_passing_subsets(["parser", "formatter"], lambda selected: {
        "trigger": "parser" in selected, "protected": "formatter" not in selected,
    })
    return {"scope": "constructed demo", "quality_regression": compare_rounds(prior, retest),
            "patch_scope": patch}


def main():
    parser = ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="run the constructed example")
    source.add_argument("--input", type=Path, help="JSON with before/after paired records and optional pairs")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.demo:
        result = demo()
    else:
        data = read(args.input)
        def index(rows):
            result = {(r["task_id"], r["item_id"]): {k: r[k] for k in ("direct", "skill")} for r in rows}
            if len(result) != len(rows):
                raise ValueError("Duplicate task/item")
            return result
        result = {"quality_regression": compare_rounds(index(data["before"]), index(data["after"])),
                  "native_meter": assess_cost(data.get("pairs", []))}
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
