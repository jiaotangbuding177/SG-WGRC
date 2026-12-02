import itertools
import json
from copy import deepcopy
from pathlib import Path
import random
import unittest

from group_workflows import group_recovered
from workflow_merge import unordered


class GroupingTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(Path(__file__).with_name("merge_example.json").read_text(encoding="utf-8"))

    def run_group(self):
        return group_recovered(self.data, self.data["sessions"], self.data["annotations"])

    def test_basis_and_source_provenance(self):
        result = self.run_group()
        self.assertEqual(result["groups"], [{"members": ["i1", "i2"]}, {"members": ["i3"]}])
        self.assertEqual([r["decision"] for r in result["pairs"]], ["merge", "separate", "separate"])
        self.assertEqual(len(result["compiled"][0]["steps"]), 3)
        self.assertEqual(result["pairs"][1]["basis_conflicts"][0]["slot"], "price")
        for step in result["compiled"][0]["steps"]:
            self.assertEqual({row["source"] for row in step["support"]}, {"demo-A", "demo-B"})

    def test_mandatory_delivery_and_missing_evidence(self):
        a = self.data["annotations"]["i2"]
        self.data["sessions"][1]["turns"][0]["content"] += "另需形成审批决定。"
        a["goal_contract"].update(deliverable_id="approval_decision",
                                  evidence=[{"turn_id":"m0", "quote":"另需形成审批决定"}])
        pair = self.run_group()["pairs"][0]
        self.assertEqual((pair["decision"],pair["goal_conflicts"]), ("separate", ["deliverable_id"]))
        del self.data["annotations"]["i2"]
        self.assertEqual(self.run_group()["pairs"][0]["decision"], "partial_or_review")

    def test_required_extra_step_prevents_partial_match_becoming_a_merge(self):
        row = self.data["instances"][0]
        row["operations"].append("追踪收件方授权")
        self.data["sessions"][0]["turns"][-1]["content"] += "已核对收件方授权。"
        self.data["annotations"]["i1"]["steps"].append({
            "id":"s4", "operation":row["operations"][-1], "operation_id":"check_authority",
            "input_types":["authority_record"], "output_types":["signed_approval"],
            "evidence":[{"turn_id":"m3","quote":"已核对收件方授权"}]})
        pair = self.run_group()["pairs"][0]
        self.assertEqual(pair["step_coverage"], .75)
        self.assertEqual((pair["decision"],pair["unmatched_required"]["left"]), ("partial_or_review", [3]))

    def test_reject_unchecked_criteria_and_invented_or_user_only_step_citations(self):
        del self.data["annotations"]["i1"]["decision_rules"]
        del self.data["annotations"]["i2"]["decision_rules"]
        self.assertEqual(self.run_group()["pairs"][0]["decision"], "partial_or_review")
        refs = self.data["annotations"]["i2"]["steps"][0]["evidence"]
        refs[0].update(turn_id="m1", quote="this quote is absent")
        with self.assertRaisesRegex(ValueError, "absent"):
            self.run_group()
        refs[0].update(turn_id="m0", quote="最终核价")
        with self.assertRaisesRegex(ValueError, "without execution"):
            self.run_group()

    def test_non_independent_sources_stay_separate(self):
        self.data["sessions"][1]["component_id"] = self.data["sessions"][0]["component_id"]
        self.assertEqual(self.run_group()["pairs"][0]["decision"], "insufficient")

    def test_empty_rule_list_abstains_until_absence_is_grounded(self):
        for t in self.data["annotations"].values():
            t["decision_rules"] = []
        self.assertEqual([p["decision"] for p in self.run_group()["pairs"]], ["partial_or_review"] * 3)
        for i, key in enumerate(("i1", "i2")):
            session = self.data["sessions"][i]
            session["turns"][0]["content"] = "比较到货总价并交付采购比价表。本次未限定核价依据。"
            self.data["annotations"][key]["no_exclusive_basis_evidence"] = [
                {"turn_id": "m0", "quote": "本次未限定核价依据"}]
        self.assertEqual(self.run_group()["pairs"][0]["decision"], "merge")

    def test_distinct_optional_actions_are_retained_with_their_own_sources(self):
        for i, key in enumerate(("i1", "i2")):
            name = ["导出内部归档表", "导出外部归档表"][i]
            session = self.data["sessions"][i]
            session["turns"].append({"id":"m4", "role":"assistant", "content":name})
            row = self.data["instances"][i]
            row["operations"].append(name)
            row["turn_ids"].append("m4")
            self.data["annotations"][key]["steps"].append({
                "id":"s4", "operation":name, "operation_id":["archive_internal","archive_external"][i],
                "input_types":["comparison_table"], "output_types":["archived_record"], "required":False,
                "depends_on":["s3"], "evidence":[{"turn_id":"m4","quote":name}]})
        result = self.run_group()
        pair = result["pairs"][0]
        self.assertEqual((pair["decision"],pair["left_only"],pair["right_only"]), ("merge",[3],[3]))
        package = result["compiled"][0]
        self.assertFalse(package["steps"][3]["observed_in_all"])
        self.assertEqual(len(package["unmatched_occurrences"]),1)

    def set_precedences(self, edges):
        # All three coded examples now share the same price basis, with distinct sources.
        clone = deepcopy(self.data["sessions"][1])
        clone.update(id="demo-C", component_id="component-C")
        self.data["sessions"][2] = clone
        third = deepcopy(self.data["annotations"]["i2"])
        third["session_id"] = "demo-C"
        self.data["annotations"]["i3"] = third
        for annotation, precedence in zip(self.data["annotations"].values(), edges):
            annotation["trace_order_verified"] = False
            steps = annotation["steps"]
            for step in steps:
                step["depends_on"] = []
            for a,b in precedence:
                steps[b]["depends_on"].append(steps[a]["id"])

    def test_pairwise_compatibility_does_not_authorize_a_joint_dependency_cycle(self):
        self.set_precedences([[(0,1)],[(1,2)],[(2,0)]])
        result = self.run_group()
        self.assertEqual([p["decision"] for p in result["pairs"]], ["merge"] * 3)
        self.assertEqual([len(g["members"]) for g in result["groups"]], [2,1])
        self.assertEqual(result["group_conflicts"], [
            {"members":["i1","i2","i3"], "reason":"incompatible_combined_dependencies"}])

    def test_compatible_group_compiles_all_witnessed_dependencies(self):
        self.set_precedences([[],[(2,0)],[(0,1)]])
        result = self.run_group()
        self.assertEqual(len(result["groups"]),1)
        self.assertEqual([s["support"][0]["step_index"] for s in result["compiled"][0]["steps"]], [2,0,1])

    def test_three_source_precedence_against_all_linear_orders(self):
        # Each source reports zero or one directed edge between three common steps.
        assignments = [(), *((edge,) for edge in itertools.permutations(range(3), 2))]
        orders = list(itertools.permutations(range(3)))
        permitted = hidden_cycles = 0
        for edges in itertools.product(assignments, repeat=3):
            self.set_precedences(edges)
            result = self.run_group()
            allowed = {order for order in orders if all(order.index(a) < order.index(b)
                                                        for source in edges for a,b in source)}
            self.assertEqual(len(result["groups"]) == 1, bool(allowed), edges)
            if allowed:
                compiled = tuple(s["support"][0]["step_index"] for s in result["compiled"][0]["steps"])
                self.assertIn(compiled, allowed, edges)
                permitted += 1
            elif all(p["decision"] == "merge" for p in result["pairs"]):
                hidden_cycles += 1
        self.assertEqual((permitted, hidden_cycles), (223, 12))

    def test_declared_trace_order_must_be_supported_by_cited_positions(self):
        annotations = self.data["annotations"]["i1"]["steps"]
        annotations[0]["evidence"], annotations[1]["evidence"] = annotations[1]["evidence"], annotations[0]["evidence"]
        with self.assertRaisesRegex(ValueError, "declared order"):
            self.run_group()

    def test_assignment_against_exhaustive_search_and_long_trace(self):
        rng = random.Random(42)
        for m,n in [(1,4),(2,4),(3,3),(4,4)]:
            for _ in range(20):
                mat = [[rng.randrange(5) for _ in range(n)] for _ in range(m)]
                best = max(sum(mat[i][j] for i,j in enumerate(perm))
                           for perm in itertools.permutations(range(n),m))
                for weights in (mat, list(zip(*mat))):
                    match = unordered(weights)
                    self.assertEqual(sum(weights[i][j] for i,j in match), best)
        mat = [[int(j==19-i) for j in range(20)] for i in range(20)]
        self.assertEqual(unordered(mat), [(i,19-i) for i in range(20)])


if __name__ == "__main__":
    unittest.main()
