import unittest
from constrained_cluster import cluster


def make(n, operations=None, components=None):
    ops = operations or [["read", "check", "write"]] * n
    names = [chr(ord("a") + i) for i in range(n)]
    return [{"id": k, "goal": "prepare a report", "operations": ops[i],
             "component_id": (components or names)[i]} for i, k in enumerate(names)]


def same(a, b, pairs=None):
    return {"left": a, "right": b, "decision": "same", "alignment": pairs or [[0, 0], [1, 1], [2, 2]], "reason": "consistent main process"}


def differs(a, b, decision="different"):
    return {"left": a, "right": b, "decision": decision, "alignment": [], "reason": "different business objective"}


class TestConstrainedCluster(unittest.TestCase):
    @staticmethod
    def members(result):
        return {frozenset(g["members"]) for g in result["groups"]}

    def test_sparse_chain_unknown_is_not_negative(self):
        r = cluster(make(3), [same("a", "b"), same("b", "c"), differs("a", "c", "uncertain")])
        self.assertEqual(self.members(r), {frozenset("abc")})
        self.assertEqual(r["groups"][0]["positive_witness_count"], 2)

    def test_negative_blocks_transitive_join(self):
        r = cluster(make(3), [same("a", "b"), same("b", "c"), differs("a", "c")])
        self.assertNotIn(frozenset("abc"), self.members(r))
        self.assertEqual(r["diagnostics"]["current_merge_deferrals"]["explicit_negative_or_partial"], 1)

    def test_partial_is_conflict(self):
        r = cluster(make(3), [same("a", "b"), same("b", "c"), differs("a", "c", "partial")])
        self.assertEqual(len(r["groups"]), 1)
        self.assertEqual(len(r["groups"][0]["members"]), 2)

    def test_single_bridge_between_established_clusters(self):
        r = cluster(make(4), [same("a", "b"), same("c", "d"), same("b", "c")],
                    {("a", "b"): 1, ("c", "d"): 1, ("b", "c"): 0})
        self.assertEqual(self.members(r), {frozenset("ab"), frozenset("cd")})
        self.assertEqual(r["diagnostics"]["current_merge_deferrals"]["single_bridge_between_established_groups"], 1)

    def test_two_cross_witnesses_allow_merge(self):
        r = cluster(make(4), [same("a", "b"), same("c", "d"), same("b", "c"), same("a", "d")],
                    {("a", "b"): 1, ("c", "d"): 1})
        self.assertEqual(self.members(r), {frozenset("abcd")})

    def test_conflicting_step_correspondences(self):
        # a0=b0=c0 but a1=c0 implies two a positions in one slot.
        ops = [["p", "q", "r"]] * 3
        r = cluster(make(3, ops), [same("a", "b"), same("b", "c"), same("a", "c", [[1, 0], [2, 1]])])
        self.assertNotIn(frozenset("abc"), self.members(r))
        self.assertTrue(r["diagnostics"]["historical_merge_deferrals"].get("duplicate_step_slot"))

    def test_no_evidence_no_group(self):
        r = cluster(make(3), [differs("a", "b", "uncertain")])
        self.assertEqual(r["groups"], [])
        self.assertEqual(r["diagnostics"]["unassigned_instances"], 3)

    def test_empty_alignment_abstains(self):
        r = cluster(make(2), [{"left": "a", "right": "b", "decision": "same", "alignment": []}])
        self.assertEqual(r["groups"], [])
        self.assertEqual(r["diagnostics"]["rejected_observations"]["invalid_positive_alignment"], 1)

    def test_same_component_not_independent_but_can_attach(self):
        r = cluster(make(3, components=["x", "x", "y"]), [same("a", "b"), same("a", "c"), same("b", "c")])
        self.assertEqual(self.members(r), {frozenset("abc")})
        self.assertEqual(r["groups"][0]["component_count"], 2)
        self.assertEqual(r["diagnostics"]["rejected_observations"]["same_or_unknown_source_component"], 1)

    def test_single_operation_summary(self):
        r = cluster(make(2, operations=[["do"], ["do"]]), [same("a", "b", [[0, 0]])])
        self.assertEqual(self.members(r), {frozenset("ab")})

    def test_reversed_pair_orientation(self):
        r = cluster(make(2, operations=[["p", "q"], ["x", "p", "q"]]), [same("b", "a", [[1, 0], [2, 1]])])
        self.assertEqual(self.members(r), {frozenset("ab")})

    def test_contradictory_repeat_cannot_link(self):
        r = cluster(make(2), [same("a", "b"), differs("a", "b")])
        self.assertEqual(r["groups"], [])
        self.assertEqual(r["diagnostics"]["rejected_observations"]["contradictory_semantic_judgment"], 1)

    def test_core_guard_prevents_fragment_bridge(self):
        ops = [["p", "q", "r", "s"]] * 3
        a = same("a", "b", [[0, 0], [1, 1]])
        b = same("b", "c", [[2, 2], [3, 3]])
        r = cluster(make(3, ops), [a, b])
        self.assertNotIn(frozenset("abc"), self.members(r))
        self.assertEqual(r["diagnostics"]["current_merge_deferrals"]["shared_core_not_supported"], 1)

    def test_deterministic_input_order(self):
        x, j = make(4), [same("a", "c"), same("b", "c"), same("c", "d")]
        a, b = cluster(x, j), cluster(list(reversed(x)), list(reversed(j)))
        self.assertEqual(self.members(a), self.members(b))


if __name__ == "__main__":
    unittest.main()
