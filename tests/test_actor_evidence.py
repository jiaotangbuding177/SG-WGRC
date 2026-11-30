"""Native evidence and accounting regressions with simulated Docker/provider boundaries."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from openclaw.lib.native_budget import AdmissionLedger
from pipeline import actor
from pipeline.model import save


class ActorEvidenceTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.package = self.root / "demo"
        self.resource = "resources/templates/brief.txt"
        template = self.package / self.resource
        template.parent.mkdir(parents=True)
        template.write_text("Title", encoding="utf-8")
        self.step = "Write the brief using the provided decision."
        self.body = (
            "---\nname: demo\ndescription: Prepare a brief.\n---\n## Workflow\n"
            + self.step
        )
        (self.package / "SKILL.md").write_text(self.body, encoding="utf-8")
        self.task = {
            "id": "report",
            "prompt": "Prepare a brief.",
            "split": "evolution",
            "inputs": {"memo.txt": "Approved"},
            "deliverables": ["brief.txt"],
        }
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        self.events = []
        self.helper = []

    @staticmethod
    def tool(name, args, text):
        identity = name + "/" + str(len(text))
        return [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "toolCall",
                        "name": name,
                        "id": identity,
                        "arguments": args,
                    }
                ],
            },
            {
                "role": "toolResult",
                "toolCallId": identity,
                "content": [{"type": "text", "text": text}],
                "details": {"exitCode": 0},
            },
        ]

    def prepare(self, judge, *, delivery=True):
        profile = self.root / "profile.json"
        save(
            profile,
            {
                "model": "local-fixture",
                "base_url": "https://example.invalid",
                "context_tokens": 90,
                "context_window": 100,
                "max_tokens": 10,
            },
        )

        @contextmanager
        def meter(runtime, settings, root, credentials):
            save(
                root / "model_http/one/receipt.json",
                {
                    "status": "COMPLETE",
                    "http_status": 200,
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3},
                },
            )
            yield credentials, SimpleNamespace(snapshot=lambda: {"calls": ["one"]})

        def native(command, **kwargs):
            transport = self.run_dir / "openclaw_transport"
            transport.mkdir()
            (transport / "session_events.jsonl").write_text(
                "\n".join(map(json.dumps, self.events)), encoding="utf-8"
            )
            events = [
                dict(agent_id="eval", session_id="helper", seq=i, native_event=e)
                for i, e in enumerate(self.helper, 1)
            ]
            (transport / "all_session_events.jsonl").write_text(
                "\n".join(map(json.dumps, events)), encoding="utf-8"
            )
            out = Path(kwargs["cwd"]) / "outputs"
            out.mkdir()
            (out / "brief.txt").write_text("Decision: approved.", encoding="utf-8")
            return SimpleNamespace(returncode=0)

        inspection = {
            "passed": delivery,
            "files": {
                "brief.txt": {
                    "status": "passed" if delivery else "failed",
                    "reason": "fixture format inspection",
                }
            },
        }
        with (
            patch.dict(os.environ, {"SGWGRC_MODEL_CONFIG": str(profile)}),
            patch.object(actor, "_meter", meter),
            patch.object(
                actor.subprocess, "check_output", return_value="sha256:" + "a" * 64
            ),
            patch.object(actor.subprocess, "run", side_effect=native),
            patch("pipeline.delivery.inspect_deliverables", return_value=inspection),
        ):
            return actor.make_actor(judge)(self.task, self.package, {}, self.run_dir)

    def optimistic(self, stage, prompt, payload):
        refs = [
            k
            for k in payload["observations"]
            if k.startswith(("action:", "native-use:"))
        ]
        return {
            "workflow_reused": {
                "demo": {"value": True, "workflow_step": self.step, "citations": refs}
            },
            "reused": True,
            "delivery_passed": True,
            "citations": {"reused": refs, "delivery_passed": ["output:brief.txt"]},
        }

    def test_template_read_without_skill_read_or_work_is_not_adoption(self):
        self.events = self.tool(
            "read", {"path": "/workspace/skills/demo/" + self.resource}, "Title"
        )
        receipt = self.prepare(self.optimistic)
        self.assertIsNone(receipt["reused"])
        self.assertEqual(receipt["library_usage"]["fully_read"], [])
        self.assertIn(self.resource, receipt["library_usage"]["resources"]["demo"])
        self.assertIn(
            "/workspace/outputs/brief.txt",
            actor._load(self.run_dir / "request.json")["input"],
        )

    def test_helper_read_and_work_are_attributed_within_the_same_session(self):
        self.helper = self.tool(
            "read", {"path": "/workspace/skills/demo/SKILL.md"}, self.body
        )
        self.helper += self.tool(
            "write", {"path": "/workspace/outputs/brief.txt"}, "written"
        )
        receipt = self.prepare(self.optimistic)
        self.assertTrue(receipt["reused"])
        self.assertEqual(receipt["library_usage"]["fully_read"], ["demo"])
        evidence = actor._load(self.run_dir / "observations.json")["evidence"]
        self.assertEqual(
            evidence["action:demo:eval/helper:4"]["session"], "eval/helper"
        )

    def test_parent_read_does_not_attribute_helper_action(self):
        self.events = self.tool(
            "read", {"path": "/workspace/skills/demo/SKILL.md"}, self.body
        )
        self.helper = self.tool(
            "write", {"path": "/workspace/outputs/brief.txt"}, "written"
        )
        self.assertIsNone(self.prepare(self.optimistic)["reused"])

    def test_failed_judge_keeps_business_usage_and_reader_rejection(self):
        def unavailable(*args):
            self.assertTrue((self.run_dir / "execution.json").is_file())
            raise TimeoutError()

        receipt = self.prepare(unavailable, delivery=False)
        self.assertEqual(
            (receipt["tokens"], receipt["calls"], receipt["delivery_passed"]),
            (13, 1, False),
        )
        self.assertEqual(
            actor._load(self.run_dir / "execution.json")["evidence_review_status"],
            "failed",
        )

    def test_provider_contradiction_is_unknown_in_ledger_and_receipt(self):
        ledger = AdmissionLedger(
            max_requests=2,
            max_io_tokens=200,
            max_seconds=10,
            reservation_tokens=100,
            reservation_basis="test",
            model="local-fixture",
        )
        usage = {"input_tokens": 24, "output_tokens": 16, "total_tokens": 5}
        ledger.admit("one", model="local-fixture")
        ledger.settle("one", usage=usage)
        save(
            self.root / "model_http/one/receipt.json",
            {"http_status": 200, "status": "COMPLETE", "usage": usage},
        )
        self.assertEqual(
            actor._usage(self.root, ledger.snapshot()),
            {"calls": 1, "tokens": None, "usage_complete": False},
        )
