"""Locate a paired trial deficit on an evidenced, ordered chain of skill outputs."""
import argparse
import json
from math import isfinite
from pathlib import Path

from repair_replay import assess_cost, read


def evidence(refs):
    return isinstance(refs, list) and bool(refs) and all(isinstance(x, str) and x.strip() for x in refs)


def number(x):
    return type(x) in (int, float) and isfinite(x)


def localize(steps, row):
    """Each checkpoint tests the *same* item on an explicitly supplied linear dependency chain."""
    direct, skill = row.get("direct"), row.get("skill")
    requirement = row.get("requirement") or row["item_id"]
    result = dict(task_id=row["task_id"], item_id=row["item_id"], requirement=requirement,
                  direct=direct, skill=skill, evidence=row.get("evidence", []),
                  candidate_steps=[], next_probe=None, actions=[])
    floor = row.get("floor")
    if floor is None:
        delta = skill - direct if number(skill) and number(direct) and evidence(result["evidence"]) else None
        return dict(result, floor=None, state="score_only", observed_delta=delta)
    if floor is not None and not number(floor):
        raise ValueError("An absolute acceptance floor must be finite")
    result["floor"] = floor
    if not (number(direct) and number(skill) and evidence(result["evidence"])):
        return dict(result, state="need_paired_evidence")
    if max(direct, skill) < floor:
        return dict(result, state="both_arms_below_floor",
                    actions=[{"operation": "inspect_shared_input_executor_and_rubric"}])
    if skill >= floor:
        return dict(result, state="no_deficit")
    chain = row.get("chain", [])
    ids = [point["step"] for point in chain]
    if len(set(ids)) != len(ids) or any(step not in steps for step in ids):
        raise ValueError("Each checkpoint must refer to a distinct, known workflow step")
    if [s for s in steps if s in ids] != ids:
        raise ValueError("Checkpoint order conflicts with the declared workflow")
    if not chain:
        return dict(result, state="need_dependency_chain",
                    actions=[{"operation": "bind_scored_deliverable_to_producing_steps"}])
    # A missing observation cannot exclude that step as the origin of the error.
    # Stop at the scored checkpoint; later steps cannot explain its value.
    observed = {point["step"]: point for point in chain}
    ordered_steps = list(steps)
    prefix = ordered_steps[:ordered_steps.index(ids[-1]) + 1]
    chain = [observed.get(step, {"step": step, "status": "unknown"}) for step in prefix]
    ids = prefix
    states = []
    for point in chain:
        state = point.get("status", "unknown")
        if state not in ("pass", "fail", "unknown"):
            raise ValueError("Invalid checkpoint status")
        if state != "unknown" and not evidence(point.get("evidence")):
            raise ValueError("Observed checkpoints require evidence references")
        states.append(state)
    result["checkpoints"] = chain
    if states[-1] != "fail":
        return dict(result, state="need_failed_output_check",
                    actions=[{"operation": "verify_scored_item_at_final_output", "step": ids[-1]}])
    intervals = []
    last_pass, failing = -1, False
    for i, state in enumerate(states):
        if state == "pass":
            last_pass, failing = i, False
        elif state == "fail" and not failing:
            intervals.append(ids[last_pass + 1:i + 1])
            failing = True
    result["divergence_intervals"] = intervals
    result["candidate_steps"] = [step for interval in intervals for step in interval]
    for candidates in intervals:
        if len(candidates) > 1:
            # A median boundary minimizes the largest remaining contiguous set
            # under the single-first-divergence hypothesis for this interval.
            boundary = candidates[(len(candidates) - 1) // 2]
            if result["next_probe"] is None:
                result["next_probe"] = boundary
            result["actions"].append({"operation": "check_intermediate_output", "step": boundary,
                                      "test": requirement, "resources": steps[boundary]})
        else:
            step = candidates[0]
            result["actions"].append({"operation": "propose_scoped_change", "step": step,
                                      "targets": ["SKILL.md#" + step, *steps[step]],
                                      "acceptance_check": requirement,
                                      "rerun_trigger_and_protected_items": True})
    if len(intervals) > 1:
        return dict(result, state="multiple_divergences")
    return dict(result, state="need_checkpoint" if result["next_probe"] else "localized_boundary")


def plan_review(workflow, review, items=()):
    """Consume pipeline.validate review pairs plus any separately scored item evidence."""
    steps = {s["id"]: [u["path"] for u in s.get("uses", [])] for s in workflow["steps"]}
    if not steps or len(steps) != len(workflow["steps"]):
        raise ValueError("Workflow must contain uniquely named ordered steps")
    pairs = review.get("pairs", [])
    tasks = {p["task_id"] for p in pairs}
    if len(tasks) != len(pairs):
        raise ValueError("Duplicate paired task")
    observations = []
    seen = set()
    for row in items:
        key = (row["task_id"], row["item_id"])
        if key in seen or key[0] not in tasks:
            raise ValueError("Duplicate item or task outside the paired trial")
        seen.add(key)
        observations.append(localize(steps, row))
    return {"items": observations, "unscoped_issues": review.get("issues", []),
            "cost": assess_cost(pairs), "requires_paired_retest": True}


def regression_gate(previous_items, current_items):
    """Compare all frozen item scores. The caller binds the rubric, tasks and artifact versions."""
    result = {"status": "pending", "unresolved": [], "regressions": [], "score_changes": [], "reason": ""}

    def index(rows):
        items = {}
        for row in rows:
            key = (row["task_id"], row["item_id"])
            if key in items:
                raise ValueError("Duplicate task/item in version")
            items[key] = row
        return items

    old, new = index(previous_items), index(current_items)
    if not old or old.keys() != new.keys():
        return dict(result, reason="protected_item_set_missing_or_changed")
    for key in sorted(old):
        before, after = old[key], new[key]
        if before.get("floor") is None and after.get("floor") is None:
            result["score_changes"].append({"task_id":key[0], "item_id":key[1], "before":before.get("skill"),
                                            "after":after.get("skill")})
            continue
        if not all(number(r.get("direct")) and number(r.get("skill")) and
                   evidence(r.get("evidence")) for r in (before, after)):
            return dict(result, reason="paired_scores_or_evidence_missing")
        if (before.get("floor") != after.get("floor") or before["direct"] != after["direct"]
                or before.get("requirement") != after.get("requirement")):
            return dict(result, reason="acceptance_condition_or_direct_score_changed")
        floor = before.get("floor")
        if floor is not None and not number(floor):
            raise ValueError("Invalid acceptance floor")
        target = floor
        entry = {"task_id": key[0], "item_id": key[1], "before": before["skill"],
                 "after": after["skill"], "required": target}
        if before["skill"] < target and after["skill"] < target:
            result["unresolved"].append(entry)
        if after["skill"] < min(target, before["skill"]):
            result["regressions"].append(entry)
    if result["unresolved"] or result["regressions"]:
        return dict(result, status="reject", reason="remaining_or_new_deficit")
    if len(result["score_changes"]) == len(old):
        return dict(result, status="not_applicable", reason="no_frozen_item_floors")
    return dict(result, status="pass", reason="all_protected_items_meet_target")


def demo():
    """Execute two controlled errors; hide one checkpoint to demonstrate incomplete evidence."""
    from probe_repair import batch_case, execute, price_case, variant

    steps = ["parse", "decide", "export"]
    workflow = {"steps": [{"id": s, "uses": []} for s in steps]}
    pairs, rows, traces = [], [], {}
    for name, case, broken in (("quote", price_case(), 1), ("batch", batch_case(), 2)):
        reference = execute(case.stages, case.trigger)
        assisted = execute(variant(case.stages, {broken: case.faults[broken]}), case.trigger)
        points = []
        traces[name] = {}
        for i, step in enumerate(steps):
            status = "pass" if reference[i] == assisted[i] else "fail"
            trace_ref = f"#/fixture_traces/{name}/{step}"
            if name == "batch" and step == "decide":
                points.append({"step": step, "status": "unknown"})
            else:
                traces[name][step] = {"expected": reference[i], "actual": assisted[i]}
                points.append({"step": step, "status": status, "evidence": [trace_ref]})
        requirement = {"quote": "Select the price for the ordered quantity and preserve its source row.",
                       "batch": "Preserve both records for a batch shared by two products."}[name]
        rows.append({"task_id": name, "item_id": "deliverable", "requirement": requirement, "floor": 1,
                     "direct": int(reference[-1] == case.expected), "skill": int(assisted[-1] == case.expected),
                     "evidence": [f"#/fixture_traces/{name}/export"], "chain": points})
        pairs.append({"task_id": name, "direct": {}, "skill": {}})
    return {**plan_review(workflow, {"pairs": pairs}, rows), "fixture_traces": traces,
            "scope": "Constructed mechanism examples, executed locally."}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="JSON containing workflow, review and optional items")
    source.add_argument("--demo", action="store_true", help="run two constructed examples")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if args.demo:
        result = demo()
    else:
        data = read(args.input)
        result = plan_review(data["workflow"], data["review"], data.get("items", []))
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
