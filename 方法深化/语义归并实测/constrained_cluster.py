"""Evidence-constrained agglomeration of already recovered task instances.

The semantic model proposes pairwise relations and ordered operation matches;
the algorithm does not infer semantic matches from word overlap or reference
labels.  Unknown relations are neither positive nor negative observations.
An explicit negative/partial relation blocks a group merge; a single bridge
between two established groups requires another positive witness.  Sparse
positive chains can still grow when their operation correspondences support
a shared core.  The output is a proposed grouping, not a validated skill.
"""
from collections import Counter, defaultdict, deque
from math import ceil, isfinite


def _pair(a, b):
    return (a, b) if a < b else (b, a)


def _decision(value):
    text = str(value).strip().casefold().replace("-", "_").replace(" ", "_")
    if text in {"same", "same_workflow", "merge", "must_link"}:
        return "same"
    if text in {"different", "separate", "keep_separate", "cannot_link"}:
        return "different"
    if text in {"partial", "partial_overlap", "partial_workflow", "partial_or_review"}:
        return "partial"
    return "uncertain"


def _alignment(raw, na, nb):
    """Accept explicitly supplied, zero-based, order-preserving distinct pairs."""
    if not isinstance(raw, list) or not raw:
        return None
    rows = []
    for p in raw:
        if isinstance(p, dict):
            i, j = p.get("left"), p.get("right")
        elif isinstance(p, (tuple, list)) and len(p) == 2:
            i, j = p
        else:
            return None
        if type(i) is not int or type(j) is not int or not 0 <= i < na or not 0 <= j < nb:
            return None
        rows.append((i, j))
    if any(i >= k or j >= l for (i, j), (k, l) in zip(rows, rows[1:])):
        return None
    return tuple(rows)


def _component(row):
    return row.get("component_id") or row.get("session_id")


def _candidate_weight(scores, pair):
    """Tie-break evidence-based processing only; never approve an unjudged edge."""
    value = scores.get(pair, {}) if scores else {}
    if isinstance(value, dict):
        value = (value.get("goal_score", 0.0) + value.get("ordered_score", 0.0)) / 2
    if not isinstance(value, (int, float)) or not isfinite(value):
        value = 0.0
    return max(0.0, min(1.0, float(value)))


class _Union:
    def __init__(self, values):
        self.p = {v: v for v in values}

    def find(self, v):
        while self.p[v] != v:
            self.p[v] = self.p[self.p[v]]
            v = self.p[v]
        return v

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            x, y = min(a, b), max(a, b)
            self.p[y] = x


def _slot_structure(members, instances, positives, adjacency):
    """Project all observed LLM correspondences, rejecting structural conflicts.

    A slot cannot contain two different operations from one task.  Observed
    operation order in every task must be compatible with a shared slot DAG.
    Unmatched operations remain separate slots, rather than being fabricated
    into common steps.
    """
    members = set(members)
    keys = [(i, j) for i in sorted(members) for j in range(len(instances[i]["operations"]))]
    uf = _Union(keys)
    for a in sorted(members):
        for b in sorted(adjacency[a] & members):
            if a >= b:
                continue
            for i, j in positives[(a, b)]["alignment"]:
                uf.join((a, i), (b, j))
    by_slot = defaultdict(list)
    positions = {}
    for k in keys:
        s = uf.find(k)
        positions[k] = s
        by_slot[s].append(k)
    for items in by_slot.values():
        if len({a for a, _ in items}) != len(items):
            return None, "duplicate_step_slot"

    # Construct the shared partial order from every available observed sequence.
    children = {s: set() for s in by_slot}
    indeg = dict.fromkeys(by_slot, 0)
    for a in sorted(members):
        for j in range(len(instances[a]["operations"]) - 1):
            s, t = positions[(a, j)], positions[(a, j + 1)]
            if s == t:
                return None, "duplicate_step_slot"
            if t not in children[s]:
                children[s].add(t)
                indeg[t] += 1
    ready = deque(sorted(s for s, d in indeg.items() if d == 0))
    order = []
    while ready:
        s = ready.popleft()
        order.append(s)
        for t in sorted(children[s]):
            indeg[t] -= 1
            if indeg[t] == 0:
                ready.append(t)
    if len(order) != len(by_slot):
        return None, "contradictory_operation_order"

    # An established shared slot must be evidenced by different components and
    # represent a majority of the group's tasks; singleton slots are provisional.
    floor = ceil(len(members) / 2)
    core = {
        s for s, items in by_slot.items()
        if len(items) >= floor and (
            len(members) == 1 or
            len({_component(instances[a]) for a, _ in items}) >= 2
        )
    }
    return {"positions": positions, "slots": dict(by_slot), "order": order, "core": core}, None


def cluster(instances, judgments, candidate_scores=None):
    """Return non-singleton proposed workflow groups and observable diagnostics.

    instances: list of dictionaries with id, goal, operations (ordered strings)
      and preferably component_id (session_id is the fallback).
    judgments: dictionaries with left/right task IDs, decision,
      alignment=[[left index,right index],...], reason.
    candidate_scores: optional mapping sorted pair tuple -> lexical scores.

    No reference group, reference label, or true number of clusters is used.
    """
    if isinstance(instances, dict):
        instances = instances["instances"]
    idx = {}
    for row in instances:
        key = row["id"]
        steps = row["operations"]
        if not isinstance(key, str) or not key or key in idx:
            raise ValueError("Instance IDs must be unique nonempty strings")
        if not isinstance(steps, list) or not steps or not all(isinstance(s, str) and s.strip() for s in steps):
            raise ValueError("Each instance must have ordered, nonempty operations")
        if not isinstance(row.get("goal"), str) or not row["goal"].strip():
            raise ValueError("Each instance must have a nonempty goal")
        idx[key] = row

    observed = defaultdict(list)
    rejected = Counter()
    for j in judgments:
        a, b = j.get("left"), j.get("right")
        if a not in idx or b not in idx or a == b:
            rejected["unknown_or_self_pair"] += 1
            continue
        if not _component(idx[a]) or not _component(idx[b]) or _component(idx[a]) == _component(idx[b]):
            rejected["same_or_unknown_source_component"] += 1
            continue
        relation = _decision(j.get("decision"))
        alignment = None
        if relation == "same":
            alignment = _alignment(j.get("alignment"), len(idx[a]["operations"]), len(idx[b]["operations"]))
            if alignment is None:
                rejected["invalid_positive_alignment"] += 1
                relation = "uncertain"
        if a > b:
            a, b = b, a
            alignment = tuple((y, x) for x, y in alignment) if alignment else None
        observed[(a, b)].append((relation, alignment, j.get("reason", "")))

    positives, negatives = {}, set()
    unknown = set()
    for p, records in sorted(observed.items()):
        relations = {r for r, _, _ in records}
        if relations & {"different", "partial"}:
            negatives.add(p)
            if "same" in relations:
                rejected["contradictory_semantic_judgment"] += 1
            continue
        if "same" not in relations:
            unknown.add(p)
            continue
        alignments = {a for rel, a, _ in records if rel == "same"}
        if len(alignments) != 1:
            unknown.add(p)
            rejected["conflicting_positive_alignments"] += 1
            continue
        a = next(iter(alignments))
        na, nb = (len(idx[i]["operations"]) for i in p)
        coverage = len(a) / max(na, nb)
        # Require meaningful structurally witnessed overlap. One compound
        # observed step is admissible only when it covers at least half of both.
        if coverage < 0.5:
            unknown.add(p)
            rejected["insufficient_positive_alignment_coverage"] += 1
            continue
        positives[p] = {
            "alignment": a,
            "coverage": coverage,
            "score": 0.8 * coverage + 0.2 * _candidate_weight(candidate_scores, p),
            "reason": next((reason for rel, _, reason in records if rel == "same"), ""),
        }
    adj = defaultdict(set)
    negadj = defaultdict(set)
    for a, b in positives:
        adj[a].add(b)
        adj[b].add(a)
    for a, b in negatives:
        negadj[a].add(b)
        negadj[b].add(a)

    groups = {i: {i} for i in idx}
    owner = {i: i for i in idx}
    structures = {i: _slot_structure({i}, idx, positives, adj)[0] for i in idx}
    merges = []
    deferred = {}
    ordered = sorted(positives, key=lambda p: (-positives[p]["score"], p))
    attempted = set()
    # A pass repeats only when a merge occurred. A previously deferred
    # relationship can become admissible after independent support grows.
    while True:
        changed = False
        for a, b in ordered:
            u, v = owner[a], owner[b]
            if u == v:
                continue
            if u > v:
                u, v = v, u
            ga, gb = groups[u], groups[v]
            sig = (tuple(sorted(ga)), tuple(sorted(gb)))
            if sig in attempted:
                continue
            attempted.add(sig)
            cross = [
                _pair(x, y) for x in sorted(ga) for y in sorted(adj[x] & gb)
            ]
            if any(negadj[x] & gb for x in ga):
                deferred[sig] = "explicit_negative_or_partial"
                continue
            # A single positive bridge is insufficient to join two established
            # multi-instance groups. These are useful follow-up semantic queries,
            # not forced negative relations.
            if len(ga) > 1 and len(gb) > 1 and len(cross) < 2:
                deferred[sig] = "single_bridge_between_established_groups"
                continue
            sa, sb = structures[u], structures[v]
            ca, cb = set(), set()
            for x, y in cross:
                for i, j in positives[(x, y)]["alignment"]:
                    if x in ga:
                        ca.add(sa["positions"][(x, i)])
                        cb.add(sb["positions"][(y, j)])
                    else:
                        ca.add(sa["positions"][(y, j)])
                        cb.add(sb["positions"][(x, i)])
            # Verify cross-group support covers each group's previously
            # witnessed core, rather than merely matching incidental actions.
            core_a, core_b = sa["core"], sb["core"]
            if (not core_a or not core_b
                    or len(ca & core_a) < ceil(len(core_a) / 2)
                    or len(cb & core_b) < ceil(len(core_b) / 2)):
                deferred[sig] = "shared_core_not_supported"
                continue
            joined = ga | gb
            structure, conflict = _slot_structure(joined, idx, positives, adj)
            if conflict:
                deferred[sig] = conflict
                continue
            if not structure["core"]:
                deferred[sig] = "no_joint_cross_component_core"
                continue
            groups[u] = joined
            structures[u] = structure
            del groups[v], structures[v]
            for i in gb:
                owner[i] = u
            merges.append({
                "left_size": len(ga), "right_size": len(gb),
                "positive_cross_edges": len(cross),
                "common_core_slots": len(structure["core"]),
            })
            changed = True
        if not changed:
            break

    result = []
    singleton = 0
    internal_pairs = 0
    for owner_id, members in sorted(groups.items()):
        components = {_component(idx[i]) for i in members}
        components.discard(None)
        if len(members) < 2 or len(components) < 2:
            singleton += len(members)
            continue
        st = structures[owner_id]
        # Choose a weighted medoid from actually witnessed positive links.
        medoid = min(members, key=lambda i: (-sum(positives[_pair(i, j)]["score"] for j in adj[i] & members), i))
        slots = []
        for step_slot in st["order"]:
            if step_slot not in st["core"]:
                continue
            witnesses = st["slots"][step_slot]
            representative = min(witnesses, key=lambda w: (w[0] != medoid, w))
            slots.append({
                "representative_step": idx[representative[0]]["operations"][representative[1]],
                "observed_task_count": len(witnesses),
                "observed_component_count": len({_component(idx[i]) for i, _ in witnesses}),
                "step_references": [{"instance_id": i, "operation_index": j} for i, j in witnesses],
            })
        support = sorted(_pair(i, j) for i in members for j in adj[i] & members if i < j)
        internal_pairs += len(support)
        result.append({
            "members": sorted(members),
            "component_count": len(components),
            "positive_witness_count": len(support),
            "representative_instance": medoid,
            "representative_goal": idx[medoid]["goal"],
            "proposed_core_steps": slots,
            "unmatched_or_optional_slot_count": len(st["slots"]) - len(slots),
            "status": "proposed_semantic_group_not_validated_skill",
        })
    # Keep only currently relevant deferred group relations. Incremental
    # history is useful diagnostically, but not all old deferrals remain open.
    open_deferrals = Counter()
    pending = []
    for (aa, bb), reason in deferred.items():
        oa, ob = owner[aa[0]], owner[bb[0]]
        if oa == ob or set(aa) != groups[oa] or set(bb) != groups[ob]:
            continue
        open_deferrals[reason] += 1
        if len(pending) < 500:
            pending.append({"left_members": list(aa), "right_members": list(bb), "reason": reason})
    return {
        "groups": result,
        "diagnostics": {
            "instances": len(idx),
            "queried_pairs": len(observed),
            "validated_positive_edges": len(positives),
            "negative_or_partial_edges": len(negatives),
            "uncertain_edges": len(unknown),
            "positive_edges_retained_inside_groups": internal_pairs,
            "groups": len(result),
            "unassigned_instances": singleton,
            "accepted_merges": len(merges),
            "rejected_observations": dict(rejected),
            "historical_merge_deferrals": dict(Counter(deferred.values())),
            "current_merge_deferrals": dict(open_deferrals),
        },
        "merge_events": merges,
        "pending_group_checks": pending,
        "qualification": "Evidence-weighted proposed workflow membership from queried task-pair relations; unknown edges are not automatically accepted.",
    }
