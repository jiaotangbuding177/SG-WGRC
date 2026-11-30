"""Prove admission, repair, preserved usage and portable evidence without model calls."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pipeline import library
from pipeline.model import save
from pipeline.validate import validate


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.candidate = self.root / "report"
        self.candidate.mkdir()
        (self.candidate / "SKILL.md").write_text("---\nname: report\ndescription: Prepare report\n---\n",
                                                 encoding="utf-8")
        self.task = {"id": "case", "split": "evolution", "prompt": "Prepare a report.",
                     "inputs": {}, "deliverables": ["report.txt"]}

    def trial(self, actor, revise=None):
        return validate(self.candidate, [self.task], actor=actor, revise=revise, settings={},
                        out=self.root / "validation-1", library=self.root / "active")

    @staticmethod
    def receipt(calls):
        return {"calls": calls, "tokens": 10*calls, "usage_complete": True, "evidence": ["fixture"],
                "delivery_passed": True, "resource_valid": True, "reused": True}

    def test_unreduced_cost_drives_evidenced_revision_and_retains_only_current_admissions(self):
        revisions = []
        def actor(task, skill, settings, folder):
            return self.receipt(4 if skill is None else 2 if revisions else 6)
        def revise(old, feedback, new):
            issues = feedback["issues"]
            self.assertEqual({i["paired_cost"]["metric"] for i in issues}, {"calls", "tokens"})
            self.assertTrue(all(Path(i["evidence_dirs"]["skill"]).is_dir() for i in issues))
            revisions.append(feedback)
            new.mkdir()
            (new / "SKILL.md").write_text((old / "SKILL.md").read_text() + "\nUse the revised procedure.")
            return {"checks_passed": True, "evidence": ["fixture:recheck"]}
        accepted = self.trial(actor, revise)
        self.assertEqual(accepted["decision"], "admit")
        self.assertEqual(len(revisions), 1)
        receipt = Path(accepted["run_dir"]) / "decision.json"
        live = self.root / "active"
        library.publish(live, accepted["admitted_path"], receipt)
        frozen = library.freeze_admissions([receipt], self.root / "validation-2" / "library")
        empty = library.freeze_admissions([], self.root / "current")
        self.assertEqual(library.scan(empty), {})
        self.assertEqual(list(library.scan(frozen)), ["report"])
        self.assertEqual(list(library.recover(self.root, live)), ["report"])
        (self.root / "validation-1").rename(self.root / "moved-trials")
        summary = library.run([dict(self.task, split="test")], library=frozen, actor=actor,
                              settings={}, out=self.root / "runs", arms=("skill",))
        snap = Path(summary["run_dir"]) / "library"
        entry = json.loads((snap / "registry.json").read_text())["skills"]["report"]
        proof = snap / entry["source"]["decision_file"]
        self.assertTrue(proof.is_file())
        self.assertEqual(list(library.scan(snap)), ["report"])
        proof.write_text("{}")
        with self.assertRaises(ValueError):
            library.scan(snap)

    def test_confirmed_failure_reaches_revision_with_unknown_reuse(self):
        def actor(task, skill, settings, folder):
            row = self.receipt(2 if skill else 4)
            if skill:
                row.update(delivery_passed=False, reused=None, issues=["Output was empty"])
            return row
        attempted = []
        def revise(old, feedback, new):
            attempted.append(feedback)
            return {"checks_passed": None}
        decision = self.trial(actor, revise)
        self.assertEqual(len(attempted), 1)
        self.assertTrue(attempted[0]["pending_evidence"])
        self.assertEqual(decision["decision"], "pending")

    def test_review_failure_keeps_actual_native_meter(self):
        def actor(task, skill, settings, folder):
            save(folder / "execution.json", {"tokens": 17, "calls": 2, "usage_complete": True})
            raise ValueError("review failed")
        result = self.trial(actor)
        self.assertEqual(result["totals"]["direct"], {"tokens": 17, "calls": 2})
        self.assertEqual(result["decision"], "pending")
        summary = library.run([dict(self.task, split="test")], library=None, actor=actor,
                              settings={}, out=self.root / "runs", arms=("direct",))
        self.assertEqual(summary["arms"]["direct"]["tokens"], 17)
        self.assertIsNone(summary["arms"]["direct"]["task_success_rate"])

    def test_historical_record_copied_and_bound_to_files(self):
        root = self.candidate.parent
        files = {"SKILL.md": sha256((self.candidate / "SKILL.md").read_bytes()).hexdigest()}
        proof = root / "catalog.json"
        save(proof, {"matches_original_manifest": True, "sha256": {"report/SKILL.md": files["SKILL.md"]}})
        source = {"decision": "retained", "url": "https://example.org/catalog", "record": "catalog#report",
                  "record_file": "catalog.json", "record_sha256": sha256(proof.read_bytes()).hexdigest()}
        save(root / "registry.json", {"version": 1, "skills": {"report": {
             "kind": "historical", "source": source, "files": files}}})
        with TemporaryDirectory() as temp:
            run = library.run([dict(self.task, split="test")], library=root, actor=lambda *a: self.receipt(2),
                              settings={}, out=temp, arms=("skill",))
            proof.unlink()
            self.assertEqual(list(library.scan(Path(run["run_dir"]) / "library")), ["report"])


if __name__ == "__main__":
    unittest.main()
