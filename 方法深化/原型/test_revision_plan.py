"""Regression tests for ambiguous localization, quality floors, and multi-site repairs."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from probe_repair import batch_case, execute, experiment, price_case, variant
from repair_replay import assess_cost, compare_rounds, digest, minimal_passing_subsets, paired_scores, read
from revision_plan import demo, localize, regression_gate


def scored(task, before, after, **rest):
    return dict(task_id=task, item_id="item", direct=before, skill=after,
                evidence=["fixture"], **rest)


class RevisionPlanTests(unittest.TestCase):
    def test_sparse_checkpoint_visibility(self):
        # Two real executions per constructed fault. Vary only which intermediate
        # outputs are visible to the localizer, without giving it the injected position.
        ids = ["parse", "decide", "export"]
        localized = deferred = 0
        for case in (price_case(), batch_case()):
            gold = execute(case.stages, case.trigger)
            for fault in range(3):
                actual = execute(variant(case.stages, {fault: case.faults[fault]}), case.trigger)
                for mask in range(4):
                    chain = [{"step": step, "status": "pass" if actual[i] == gold[i] else "fail",
                              "evidence": ["fixture/" + step]}
                             for i, step in enumerate(ids) if i == 2 or mask & (1 << i)]
                    result = localize(dict.fromkeys(ids, []), scored("x", 1, 0, floor=1, chain=chain))
                    self.assertIn(ids[fault], result["candidate_steps"])
                    if result["state"] == "localized_boundary":
                        self.assertEqual(result["candidate_steps"], [ids[fault]])
                        localized += 1
                    else:
                        self.assertIn(result["next_probe"], result["candidate_steps"])
                        deferred += 1
        self.assertEqual((localized, deferred), (10, 14))

    def test_direct_drift_cannot_close_trigger(self):
        key = ("case", "criterion")
        previous = {key: {"direct": 10, "skill": 5}}
        for skill in (5, 6):
            result = compare_rounds(previous, {key: {"direct": 5, "skill": skill}})
            self.assertEqual(result["status"], "pending")
            self.assertFalse(result["trigger_only_accept"])

    def test_frozen_rating_scale(self):
        # Only synthetic documents and synthetic grades are constructed here.
        with TemporaryDirectory() as temp:
            trial = Path(temp)
            def save(path, data):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(data), encoding="utf-8")
            task = "demo-task"
            rubric_path = trial / "quality/rubric.json"
            save(rubric_path, {"ratings": [0, 0.5, 1], "frozen_tasks": {
                task: {"criteria": [{"id": "criterion", "weight": 2}]}}})
            assignment, scores = {}, []
            for label, arm, value in [("A", "direct", 1), ("B", "assisted", 0.5)]:
                body = f"constructed {label} document"
                artifact = trial / arm / task / "outputs/review.md"
                blind = trial / "blind" / task / (label + ".md")
                for path in (artifact, blind):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(body, encoding="utf-8")
                sha = digest(artifact)
                assignment[f"{task}/{label}"] = {"arm": arm, "sha256": sha}
                scores.append({"task_id": task, "label": label, "sha256": sha, "total": 2 * value,
                               "items": [{"id": "criterion", "weight": 2, "rating": value, "points": 2 * value}]})
            save(trial / "assignment.json", assignment)
            save(trial / "quality/blind_scores.json", {"rubric_sha256": digest(rubric_path), "scores": scores})
            self.assertEqual(paired_scores(trial), {(task, "criterion"): {"direct": 2, "skill": 1}})

            def invalid_rating(path):
                data = read(path)
                if path.name == "blind_scores.json":
                    result = data["scores"][0]
                    item = result["items"][0]
                    item["rating"] = 0.7
                    item["points"] = item["weight"] * item["rating"]
                    result["total"] = sum(x["points"] for x in result["items"])
                return data
            with patch("repair_replay.read", side_effect=invalid_rating):
                with self.assertRaisesRegex(ValueError, "invalid rating"):
                    paired_scores(trial)

    def test_exact_minimal_patch_subsets(self):
        out = minimal_passing_subsets(["a", "b", "c"], lambda selected: {
            "trigger": "a" in selected or "b" in selected, "protected": "c" not in selected})
        self.assertEqual(len(out["tested_subsets"]), 8)
        self.assertEqual(out["inclusion_minimal_passing_subsets"], [["a"], ["b"]])
        strict = minimal_passing_subsets(["a"], lambda selected: {"trigger": True, "protected": None})
        self.assertEqual(strict["inclusion_minimal_passing_subsets"], [])

    def test_both_cost_metrics_must_decline(self):
        direct = {"usage_complete": True, "calls": 3, "tokens": 100}
        for calls, tokens, complete, expected in [
            (2, 90, True, "both_lower"), (2, 100, True, "inspect_cost_traces"),
            (3, 90, True, "inspect_cost_traces"), (2, 90, False, "unmeasured"),
        ]:
            skill = {"usage_complete": complete, "calls": calls, "tokens": tokens}
            self.assertEqual(assess_cost([{"task_id": "x", "direct": direct, "skill": skill}])["status"],
                             expected)

    def test_executed_fixture(self):
        quote, batch = demo()["items"]
        self.assertEqual((quote["state"], quote["candidate_steps"]), ("localized_boundary", ["decide"]))
        self.assertEqual((batch["state"], batch["next_probe"]), ("need_checkpoint", "decide"))

    def test_distinct_failed_intervals(self):
        chain = [{"step": s, "status": st, "evidence": [s]} for s, st in
                 zip("abcd", ["pass", "fail", "pass", "fail"])]
        issue = localize(dict.fromkeys("abcd", []), scored("x", 1, 0, floor=1, chain=chain))
        self.assertEqual(issue["divergence_intervals"], [["b"], ["d"]])
        self.assertEqual(issue["state"], "multiple_divergences")

    def test_absolute_floor(self):
        row = scored("x", 10, 8, floor=7)
        self.assertEqual(localize({"x": []}, row)["state"], "no_deficit")
        self.assertEqual(regression_gate([row], [dict(row, skill=7)])["status"], "pass")
        self.assertEqual(localize({"x": []}, dict(row, direct=5, skill=4))["state"], "both_arms_below_floor")

    def test_paired_evidence_and_comparability(self):
        old, new = [scored("a", 6, 3, floor=6), scored("b", 10, 10, floor=8)], [scored("a", 6, 6, floor=6), scored("b", 10, 7, floor=8)]
        self.assertEqual(regression_gate(old, new)["regressions"][0]["task_id"], "b")
        self.assertEqual(regression_gate(old, new[:1])["status"], "pending")
        self.assertEqual(regression_gate(old, [dict(new[0], direct=5), new[1]])["status"], "pending")
        self.assertEqual(regression_gate(old, [dict(new[0], evidence=[]), new[1]])["status"], "pending")
        with self.assertRaises(ValueError):
            localize({"a": []}, dict(old[0], chain=[{"step": "a", "status": "fail"}]))

    def test_raw_score_drop_without_prespecified_floor_is_descriptive(self):
        item = scored("case", 100, 95)
        self.assertEqual(localize({"s1":[]}, item)["observed_delta"], -5)
        gate = regression_gate([item], [dict(item, skill=94.5)])
        self.assertEqual(gate["status"], "not_applicable")
        self.assertEqual(gate["score_changes"][0]["after"],94.5)
        self.assertEqual(regression_gate([item], [dict(item, floor=98)])["status"],"pending")

    def test_patch_search_on_single_and_double_faults(self):
        for case in (price_case(), batch_case()):
            for row in experiment(case, search_patches=True):
                with self.subTest(case=case.name, injected=row["injected"]):
                    self.assertEqual(len(row["patch_search"]["trials"]), 8)
                    self.assertEqual(row["patch_search"]["inclusion_minimal"], [row["injected"]])


if __name__ == "__main__":
    unittest.main()
