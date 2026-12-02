"""Label-free selection of model queries for a sparse workflow candidate graph.

The scheduler never reads the reference clustering.  Existing retrieval scores
are only ranking features, not semantic judgments.  A temporary union-find of
observed ``same`` judgments is used to choose informative next edges, not to
produce the final grouping.  ``budget`` is the number of NEW relationships to
query in one invocation; callers can run small batches and pass back judgments
to make the fixed-budget experiment genuinely adaptive.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from heapq import heapify, heappop, heappush
from math import isfinite, log1p, sqrt


SAME = {"same", "same_workflow", "merge", "positive", "must_link"}
NEGATIVE = {"different", "partial", "keep_separate", "negative", "cannot_link"}
UNCERTAIN = {"uncertain", "unresolved", "unknown", "review"}


def _pair(left, right):
    return tuple(sorted((str(left), str(right))))


def _unit(value):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return 0.0
    return max(0.0, min(1.0, value)) if isfinite(value) else 0.0


def relevance(edge):
    """A priori lexical/step score, independent of model responses and labels.

    Coverage alone is weak evidence (even a low lexical score can align one
    step).  Its contribution is gated by goal/operation similarity.
    """
    goal = _unit(edge.get("goal_score", 0.0))
    step = _unit(edge.get("ordered_score", 0.0))
    coverage = _unit(edge.get("step_coverage", 0.0))
    return 0.45 * goal + 0.45 * step + 0.10 * coverage * sqrt(goal * step)


class _UnionFind:
    def __init__(self, nodes):
        self.parent = {node: node for node in nodes}
        self.size = {node: 1 for node in nodes}

    def find(self, node):
        while node != self.parent[node]:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def union(self, left, right):
        a = self.find(left)
        b = self.find(right)
        if a == b:
            return
        # Size first, canonical ID on ties: stable across runs/batches.
        if (self.size[a], a) < (self.size[b], b):
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def _nodes(instances):
    if isinstance(instances, dict):
        # Accept either an instance mapping or a top-level instances wrapper.
        if "instances" in instances:
            return _nodes(instances["instances"])
        return {str(key) for key in instances}
    return {str(item["id"]) if isinstance(item, dict) else str(item) for item in instances}


def _judgment_map(judgments, nodes):
    """A successful uncertain answer is a completed query; failed calls aren't.

    The final judgment in the sequence is authoritative if the caller explicitly
    re-evaluated a pair.  Unknown fields/failure records are intentionally ignored.
    """
    latest = {}
    if isinstance(judgments, dict):
        judgments = judgments.get("judgments", judgments.values())
    for item in judgments or []:
        if not isinstance(item, dict) or "left" not in item or "right" not in item:
            continue
        pair = _pair(item["left"], item["right"])
        if pair[0] == pair[1] or not set(pair) <= nodes:
            continue
        decision = str(item.get("decision", "")).lower().strip()
        if decision in SAME:
            latest[pair] = "same"
        elif decision in NEGATIVE:
            latest[pair] = "negative"
        elif decision in UNCERTAIN:
            latest[pair] = "uncertain"
    return latest


def select_edges(instances, edges, judgments, budget, mode="active"):
    """Return up to ``budget`` unevaluated candidate rows in deterministic order.

    Args:
        instances: list of instance dicts with id, or an id->instance mapping.
        edges: iterable of dicts with left/right and retrieval/step scores.
        judgments: past semantic judgments with left/right/decision.
        budget: incremental relationship budget (not request count).
        mode: 'rank' = fixed global relevance ranking, 'active' = coverage-aware
              ranking with observed semantic feedback.

    Active scoring has three complementary parts:
      * quality + relative nearest-neighbor ranks (protect rare workflows);
      * diminishing task/component coverage rewards and repeated-query penalty;
      * observed component bridges, uncertain endpoints, and conflict triangles.

    No count or reference grouping is supplied to the algorithm.  Temporary
    components are query hints only; neither an unknown edge nor an unverified
    lexical neighbor is promoted to a positive constraint.
    """
    if mode not in {"active", "rank"}:
        raise ValueError("mode must be 'active' or 'rank'")
    budget = int(budget)
    if budget <= 0:
        return []
    nodes = _nodes(instances)
    if not nodes:
        return []
    # Canonical pairs make input order immaterial and remove duplicate edges.
    unique = {}
    for edge in edges:
        pair = _pair(edge["left"], edge["right"])
        if pair[0] == pair[1] or not set(pair) <= nodes:
            continue
        score = relevance(edge)
        current = unique.get(pair)
        if current is None or score > current[1]:
            row = dict(edge)
            row["left"], row["right"] = pair
            unique[pair] = (row, score)
    observed = _judgment_map(judgments, nodes)
    available = {pair: value for pair, value in unique.items() if pair not in observed}
    if not available:
        return []
    if mode == "rank":
        chosen = sorted(available, key=lambda p: (-available[p][1], p))[:budget]
        return [available[p][0] for p in chosen]

    # Per-instance relative rank: an unusual task's best available candidate
    # should not always be crowded out by thousands of generic high-score edges.
    adjacency = defaultdict(list)
    for pair, (_, quality) in unique.items():
        u, v = pair
        adjacency[u].append((quality, v, pair))
        adjacency[v].append((quality, u, pair))
    relative = defaultdict(float)
    for node in sorted(adjacency):
        ordered = sorted(adjacency[node], key=lambda row: (-row[0], row[1]))
        for rank, (_, _, pair) in enumerate(ordered, 1):
            relative[pair] += 0.5 / sqrt(rank)

    components = _UnionFind(nodes)
    for pair, decision in sorted(observed.items()):
        if decision == "same":
            components.union(*pair)
    root = {node: components.find(node) for node in nodes}
    node_queries = Counter()
    root_queries = Counter()
    root_pair_queries = Counter()
    negative_root_pairs = Counter()
    unresolved = Counter()
    conflict_roots = set()
    for (u, v), decision in observed.items():
        ru, rv = root[u], root[v]
        rp = _pair(ru, rv)
        node_queries.update((u, v))
        root_queries.update((ru, rv))
        root_pair_queries[rp] += 1
        if decision == "negative":
            if ru == rv:
                # A temporary same component containing an observed negative
                # is a useful conflict signal, not a license to merge it.
                conflict_roots.add(ru)
            else:
                negative_root_pairs[rp] += 1
        elif decision == "uncertain":
            unresolved.update((u, v))

    # Static feedback for this invocation; refreshed after each response batch.
    static = {}
    for pair, (edge, quality) in available.items():
        u, v = pair
        ru, rv = root[u], root[v]
        rp = _pair(ru, rv)
        goal = _unit(edge.get("goal_score"))
        steps = _unit(edge.get("ordered_score"))
        # High goal-vs-sequence disagreement is an informative hard case only
        # when at least one ranking signal is substantial.
        ambiguity = 0.08 * abs(goal - steps) * max(goal, steps)
        feedback = 0.0
        if ru != rv:
            sa, sb = components.size[ru], components.size[rv]
            # Bounded bridge impact, not a raw size product that would favor
            # a single high-frequency workflow and amplify false bridges.
            feedback += 0.10 * min(1.0, log1p(min(sa, sb) - 1) / log1p(8)) * (0.5 + quality)
            if negative_root_pairs[rp]:
                # Already known incompatible group relationship: deprioritize
                # repetitive questions but do not infer all strangers differ.
                feedback -= 0.12
        elif ru in conflict_roots:
            feedback += 0.12 * (0.5 + quality)
        else:
            # Corroborating a clean, observed internal same component has lower
            # information gain than expanding it to a novel node.
            feedback -= 0.22
        if unresolved[u] or unresolved[v]:
            feedback += 0.07 * min(2, unresolved[u] + unresolved[v]) * quality
        static[pair] = quality + 0.20 * relative[pair] + ambiguity + feedback

    def priority(pair):
        u, v = pair
        ru, rv = root[u], root[v]
        # All these dynamic terms are non-increasing within one selection,
        # enabling exact lazy heap update instead of quadratic rescoring.
        breadth = 0.67 * (1.0 / (1 + node_queries[u]) + 1.0 / (1 + node_queries[v]))
        diversity = 0.10 * (1.0 / (1 + sqrt(root_queries[ru])) + 1.0 / (1 + sqrt(root_queries[rv])))
        repeated = 0.10 * min(2.0, log1p(root_pair_queries[_pair(ru, rv)]))
        return static[pair] + breadth + diversity - repeated

    heap = [(-priority(pair), pair) for pair in available]
    heapify(heap)
    chosen = []
    while heap and len(chosen) < budget:
        negative_upper, pair = heappop(heap)
        current = priority(pair)
        if current < -negative_upper - 1e-12:
            # The value became stale because another selected edge touched a
            # shared node/group. Reinsert with its new exact priority.
            heappush(heap, (-current, pair))
            continue
        u, v = pair
        ru, rv = root[u], root[v]
        chosen.append(available[pair][0])
        node_queries.update((u, v))
        root_queries.update((ru, rv))
        root_pair_queries[_pair(ru, rv)] += 1
    return chosen


def selection_diagnostics(rows):
    """Label-free coverage metrics for a selected edge list."""
    degrees = Counter()
    unique = set()
    for row in rows:
        p = _pair(row["left"], row["right"])
        if p in unique:
            continue
        unique.add(p)
        degrees.update(p)
    return {
        "relationships": len(unique),
        "covered_instances": len(degrees),
        "maximum_incident_queries": max(degrees.values(), default=0),
        "mean_relevance": sum(relevance(row) for row in rows) / max(1, len(rows)),
    }
