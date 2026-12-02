import random
import unittest

from query_schedule import relevance, select_edges, selection_diagnostics


def edge(a, b, g, s=None, c=1.0):
    return {"left": a, "right": b, "goal_score": g,
            "ordered_score": g if s is None else s, "step_coverage": c}


class TestQuerySchedule(unittest.TestCase):
    def test_rank_budget_and_order(self):
        nodes = ["a", "b", "c", "d"]
        graph = [edge("a", "b", 0.2), edge("a", "c", 0.8), edge("d", "c", 0.5)]
        found = select_edges(nodes, graph, [], 2, "rank")
        self.assertEqual([(e["left"], e["right"]) for e in found], [("a", "c"), ("c", "d")])

    def test_no_duplicates_or_completed_pairs(self):
        nodes = ["a", "b", "c", "d"]
        graph = [edge("a", "b", 0.7), edge("b", "a", 0.7), edge("b", "c", 0.6),
                 edge("c", "d", 0.5), edge("d", "d", 0.9), edge("a", "unknown", 1.0)]
        observed = [{"left": "c", "right": "b", "decision": "uncertain"}]
        for mode in ("active", "rank"):
            found = select_edges(nodes, graph, observed, 100, mode)
            self.assertEqual({(e["left"], e["right"]) for e in found}, {("a", "b"), ("c", "d")})

    def test_failed_record_does_not_spend_relationship_budget(self):
        graph = [edge("a", "b", 1.0)]
        self.assertEqual(select_edges(["a", "b"], graph, [{"left": "a", "right": "b", "error": "timeout"}], 1), graph)

    def test_active_breadth_beats_dense_high_score_cluster(self):
        dense = ["popular_" + str(i) for i in range(8)]
        rare = ["rare_" + str(i) for i in range(8)]
        nodes = dense + rare
        graph = [edge(a, b, 0.9) for i, a in enumerate(dense) for b in dense[i + 1:]]
        graph += [edge(rare[i], rare[i + 1], 0.35) for i in range(0, len(rare), 2)]
        rank = selection_diagnostics(select_edges(nodes, graph, [], 8, "rank"))
        active = selection_diagnostics(select_edges(nodes, graph, [], 8, "active"))
        self.assertGreater(active["covered_instances"], rank["covered_instances"])
        self.assertLess(active["maximum_incident_queries"], rank["maximum_incident_queries"])

    def test_input_permutation_determinism(self):
        nodes = [str(i) for i in range(20)]
        rng = random.Random(42)
        graph = [edge(a, b, rng.random(), rng.random()) for i, a in enumerate(nodes) for b in nodes[i + 1:]]
        observed = [{"left": "0", "right": "1", "decision": "same"},
                    {"left": "1", "right": "2", "decision": "different"}]
        expected = select_edges(nodes, graph, observed, 18, "active")
        rng.shuffle(graph)
        rng.shuffle(nodes)
        self.assertEqual(expected, select_edges(nodes, graph, observed, 18, "active"))

    def test_positive_component_internal_edge_has_lower_priority(self):
        graph = [edge("a", "b", 0.6), edge("a", "c", 0.6), edge("b", "c", 0.8),
                 edge("b", "d", 0.7), edge("c", "d", 0.7)]
        observed = [{"left": "a", "right": "b", "decision": "same"},
                    {"left": "a", "right": "c", "decision": "same"}]
        picked = select_edges(["a", "b", "c", "d"], graph, observed, 1)[0]
        self.assertIn("d", (picked["left"], picked["right"]))

    def test_budget_prefix_does_not_access_reference(self):
        nodes = ["a", "b", "c", "d"]
        graph = [edge("a", "b", 0.9), edge("b", "c", 0.8), edge("c", "d", 0.7)]
        initial = select_edges(nodes, graph, [], 1)
        observed = [dict(initial[0], decision="different")]
        remaining = select_edges(nodes, graph, observed, 100)
        self.assertEqual(len(initial), 1)
        self.assertEqual(len(remaining), 2)
        self.assertFalse(any(e["left"] == initial[0]["left"] and e["right"] == initial[0]["right"] for e in remaining))

    def test_relevance_coverage_not_dominant(self):
        self.assertLess(relevance(edge("a", "b", 0.01, 0.01, 1.0)),
                        relevance(edge("a", "b", 0.30, 0.30, 0.5)))


if __name__ == "__main__":
    unittest.main()
