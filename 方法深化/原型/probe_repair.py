"""Controlled demonstration of choosing a discriminating checkpoint before patching.

The paper supplies the two business failures. Inputs, alternative faults, and
regression cases here are constructed fixtures. No provider or enterprise data
is required. Run with Python 3.11+.
"""
from collections import defaultdict
from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import combinations
import json


def execute(stages, item):
    trace = []
    for stage in stages:
        item = stage(item)
        trace.append(item)
    return trace


def variant(stages, changes):
    return tuple(changes.get(index, stage) for index, stage in enumerate(stages))


@dataclass
class Case:
    name: str
    stages: tuple
    faults: tuple
    trigger: tuple
    expected: tuple
    checks: list
    state_names: tuple


def price_case():
    # The consumer requires both the unit price and its source row.
    def parse(x):
        qty, rows = x
        return qty, tuple(rows)

    def select(x):
        qty, rows = x
        return next((price, i + 1) for i, (lo, hi, price) in enumerate(rows) if lo <= qty <= hi)

    def export(x):
        return x

    bands = ((1, 49, 1200), (50, 99, 1050))
    checks = [((49, bands), (1200, 1)), ((50, bands), (1050, 2)),
              ((60, ((1, 120, 935),)), (935, 1)),
              ((120, ((1, 60, 600), (61, 119, 500), (120, 250, 430))), (430, 3))]
    # Mutants all produce the same wrong visible output on the trigger.
    def misread(x):
        qty, rows = x
        return qty, ((1, 999, rows[0][2]),)
    def first_band(x):
        return x[1][0][2], 1
    def stale_cell(x):
        return 1200, 1
    return Case("tiered quote", (parse, select, export), (misread, first_band, stale_cell),
                (60, bands), (1050, 2), checks, ("parsed tiers", "selected unit price and row", "delivery"))


def batch_case():
    def parse(rows):
        return tuple(rows)

    def build_index(rows):
        return tuple({row[:3]: row[3] for row in rows}.items())

    def export(index):
        return tuple(sorted(value for key, value in index))

    def last_per_batch(rows):
        return tuple({row[2]: row for row in rows}.values())

    def coarse_index(rows):
        return build_index(last_per_batch(rows))

    def last_export(index):
        return export(index[-1:])

    rows = (("supplier", "A", "B-18", "record A"), ("supplier", "B", "B-18", "record B"))
    checks = [(rows[:1], ("record A",)), (tuple(reversed(rows)), ("record A", "record B")),
              ((("one", "C", "K", "new 1"), ("one", "D", "K", "new 2"), ("two", "C", "Q", "new 3")),
               ("new 1", "new 2", "new 3"))]
    return Case("batch evidence", (parse, build_index, export), (last_per_batch, coarse_index, last_export),
                rows, ("record A", "record B"), checks, ("parsed records", "indexed records", "delivery"))


def localize(predictions, observe, available):
    # The delivery is already visible. Each new read is the only observation
    # acquired from the failing execution. Values are hashable typed snapshots.
    active = [h for h in predictions if predictions[h][-1] == observe(-1)]
    initial = len(active)
    used = []
    remaining = set(available)
    while len(active) > 1 and remaining:
        def worst_group(k):
            buckets = defaultdict(int)
            for h in active:
                buckets[predictions[h][k]] += 1
            return max(buckets.values())
        point = min(remaining, key=lambda k: (worst_group(k), k))
        if worst_group(point) == len(active):
            break
        actual = observe(point)
        used.append(point)
        remaining.remove(point)
        active = [h for h in active if predictions[h][point] == actual]
    return initial, active, used


def passing_patch_sets(current, replacements, checks):
    """Try supplied replacements against the trigger and all protected cases."""
    minimal = []
    trials = []
    indices = tuple(replacements)
    for size in range(len(indices) + 1):
        for subset in combinations(indices, size):
            changed = variant(current, {i: replacements[i] for i in subset})
            failed = [i for i, (item, expected) in enumerate(checks)
                      if execute(changed, item)[-1] != expected]
            trials.append({"steps": list(subset), "failed_checks": failed})
            if not failed and not any(set(m) < set(subset) for m in minimal):
                minimal.append(list(subset))
    return {"inclusion_minimal": minimal, "trials": trials}


def experiment(case, search_patches=False):
    stages = case.stages
    predictions = {i: execute(variant(stages, {i: fault}), case.trigger)
                   for i, fault in enumerate(case.faults)}
    rows = []
    # The experimenter injects the faults; localize() is not given their IDs.
    for size in (1, 2):
        for faults in combinations(range(len(stages)), size):
            current = variant(stages, {i: case.faults[i] for i in faults})
            observed = execute(current, case.trigger)
            assert observed[-1] != case.expected
            before, candidates, reads = localize(predictions, observed.__getitem__, range(len(stages)-1))
            no_probe = localize(predictions, observed.__getitem__, ())[1]
            checks = [(case.trigger, case.expected), *case.checks]
            def passes(patch):
                updated = variant(current, {patch: stages[patch]})
                return all(execute(updated, item)[-1] == expected for item, expected in checks)
            accepted = len(candidates) == 1 and passes(candidates[0])
            rows.append({"fixture": case.name, "injected": list(faults),
                         "final_only_candidates": before, "without_probes": no_probe,
                         "probes": [case.state_names[k] for k in reads],
                         "candidate": candidates, "patch_passed": accepted,
                         "always_patch_middle_passed": passes(1),
                         "checks_per_patch": len(checks)})
            if search_patches:
                # Search receives all three candidate replacements, never the injected fault IDs.
                rows[-1]["patch_search"] = passing_patch_sets(current, dict(enumerate(stages)), checks)
    return rows


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--search-patches", action="store_true",
                     help="execute every subset of the supplied replacement operations")
    args = cli.parse_args()
    records = [row for case in (price_case(), batch_case()) for row in experiment(case, args.search_patches)]
    singles = [r for r in records if len(r["injected"]) == 1]
    doubles = [r for r in records if len(r["injected"]) == 2]
    print(json.dumps({"scope": "constructed mechanism tests, predefined fault and patch catalogue",
                      "single_fault_cases": len(singles), "single_accepted": sum(r["patch_passed"] for r in singles),
                      "single_fixed_middle": sum(r["always_patch_middle_passed"] for r in singles),
                      "double_fault_cases": len(doubles), "double_rejected": sum(not r["patch_passed"] for r in doubles),
                      "runs": records}, indent=2))
