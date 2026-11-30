"""Offline protocol regressions. Run: python -m unittest discover -s tests.

The model, Docker execution and upstream billing are represented by fixture
receipts. Admission, publication, native request projection, observation
extraction, artifact accounting and cost aggregation use the release code.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openclaw.runtime import consumer
from pipeline import actor, library
from pipeline.model import save
from pipeline.validate import validate


class ChainTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.library = self.root / "library"
        self.task = {"id": "new-report", "split": "deployment", "prompt": "Prepare a report",
                     "inputs": {"inputs/brief.txt": "One meeting"}, "deliverables": ["report.md"]}

    def admit(self, name):
        candidate = self.root / "candidates" / name
        resource = candidate / "resources" / "scripts" / "prepare.py"
        resource.parent.mkdir(parents=True)
        resource.write_text("print('report')", encoding="utf-8")
        (candidate / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Prepare a report.\n---\nRead the brief.", encoding="utf-8")

        def trial(task, skill, settings, out):
            return {"delivery_passed": True, "reused": bool(skill), "resource_valid": bool(skill),
                    "evidence": ["fixture:trial"], "usage_complete": True,
                    "tokens": 15 if skill else 30, "calls": 2 if skill else 4}

        review = validate(candidate, [dict(self.task, split="evolution")], actor=trial, revise=None,
                          settings={}, out=self.root / "trials", library=self.library)
        decision = Path(review["run_dir"]) / "decision.json"
        library.publish(self.library, review["admitted_path"], decision)

    def test_admission_to_native_workspace(self):
        for name in ("alpha", "beta"):
            self.admit(name)
        (self.library / "unreviewed").mkdir()
        (self.library / "unreviewed" / "SKILL.md").write_text("Unverified", encoding="utf-8")
        actual = []

        def execute(task, skills, settings, out):
            workspace = out / "workspace"
            workspace.mkdir()
            request = actor._stage(task, skills, workspace)
            native = consumer.project_request(request, workspace)
            self.assertEqual(native["resources"][0]["path"], "/workspace/inputs/brief.txt")
            actual.append([s["id"] for s in native["learned_skills"]])
            outputs = workspace / "outputs"
            outputs.mkdir()
            (outputs / "report.md").write_text("Fixture report.", encoding="utf-8")
            return {"delivery_passed": True, "tokens": 51, "calls": 3, "usage_complete": True}

        summary = library.run([self.task], library=self.library, actor=execute, settings={}, out=self.root/"runs")
        self.assertEqual(actual, [[], ["alpha", "beta"]])
        self.assertEqual(summary["arms"]["skill"]["task_success_rate"], 1)
        empty = self.root / "empty"
        library.recover(self.root / "unused", empty)
        actual.clear()
        library.run([self.task], library=empty, actor=execute, settings={}, out=self.root/"runs", arms=["skill"])
        self.assertEqual(actual, [[]])
        (self.library / "alpha" / "SKILL.md").write_text("Changed after admission", encoding="utf-8")
        with self.assertRaises(ValueError):
            library.scan(self.library)

    def test_read_and_resource_evidence_are_distinct(self):
        for name in ("alpha", "beta"):
            self.admit(name)
        packages = library.scan(self.library)
        events, expected = [], {}
        resource = "resources/scripts/prepare.py"
        for name, folder in packages.items():
            body = (folder / "SKILL.md").read_text(encoding="utf-8")
            expected[name] = {"path": f"/workspace/skills/{name}/SKILL.md", "content": body}
            for tool, args, text, code in (
                    ("read", {"path": expected[name]["path"]}, body if name == "alpha" else body[:4], 0),
                    ("exec", {"command": f"python /workspace/skills/{name}/{resource}"}, "result", int(name == "beta"))):
                call = f"{name}-{tool}"
                events.append({"role": "assistant", "content": [
                    {"type": "toolCall", "name": tool, "id": call, "arguments": args}]})
                events.append({"role": "toolResult", "toolCallId": call, "toolName": tool,
                               "details": {"exitCode": code}, "content": [{"type": "text", "text": text}]})
        reads = consumer.skill_read_evidence(events, expected)
        self.assertEqual(reads["loaded_skill_ids"], ["alpha"])
        transport = self.root / "openclaw_transport"
        save(transport / "skill_reads.json", reads)
        (transport / "session_events.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
        evidence, _ = actor._observations(self.task, packages, self.root)
        uses = {key for key in evidence if key.startswith("native-use:")}
        self.assertEqual(uses, {f"native-use:alpha/{resource}"})
        self.assertFalse(any(key.startswith("action:beta:") for key in evidence))

    def test_missing_token_receipt_preserves_call_count(self):
        for key in ("0001", "0002"):
            save(self.root / "model_http" / key / "receipt.json",
                 {"status": "COMPLETE", "http_status": 200, "usage": {"prompt_tokens": 3, "completion_tokens": 4}})
        calls = ["0001", "0002"]
        self.assertEqual(actor._usage(self.root, {"calls": calls})["tokens"], 14)
        receipt = actor._usage(self.root, {"calls": calls + ["0003"]})
        self.assertEqual(receipt, {"tokens": None, "calls": 3, "usage_complete": False})
        totals = library._summarize([dict(receipt, arm="direct", delivery_passed=None)], ["direct"], 1)
        self.assertEqual(totals["direct"]["calls"], 3)
        self.assertIsNone(totals["direct"]["tokens"])


if __name__ == "__main__":
    unittest.main()
