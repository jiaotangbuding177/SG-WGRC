"""Offline contracts for recurrence, binary templates and evidence-bound repairs."""
import base64
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from pipeline.build import _files, _revision_feedback, organize, support_status
from sgwgrc import check_version


class InductionTests(unittest.TestCase):
    def test_single_source_and_user_only_observations_stay_pending(self):
        sessions = [{"id": sid, "inputs": {}, "turns": [
            {"id": "u", "role": "user", "content": "Please prepare a memo"},
            {"id": "a", "role": "assistant", "content": "Completed memo text"}]} for sid in ("A", "B")]
        def single(stage, instructions, payload):
            return {"recover": {"instances": [{"goal": "draft", "operations": ["write"], "turn_ids": ["u", "a"]}]},
                    "group": {"groups": [{"members": ["i1"]}]}}[stage]
        wf = organize(sessions[:1], single)[0]
        self.assertEqual(wf["status"], "insufficient_recurrence")
        wf["support"].append({"session_id": "B", "turn_ids": ["u", "a"]})
        self.assertIsNone(support_status(wf, sessions))
        records = [{"session_id": sid, "turn_ids": ["u"]} for sid in ("A", "B")]
        self.assertIsNotNone(support_status(wf, sessions, {"records": {"s1": records}}))
        for r in records:
            r["turn_ids"].append("a")
        self.assertIsNone(support_status(wf, sessions, {"records": {"s1": records}}))

    def test_office_template_preserves_source_bytes(self):
        data = BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr("[Content_Types].xml", "<Types/>")
            archive.writestr("xl/workbook.xml", "<workbook/>")
        original = data.getvalue()
        ref = {"base64": base64.b64encode(original).decode(), "sha256": sha256(original).hexdigest()}
        source = {"A": {"blank.xlsx": ref}}
        item = {"path": "resources/templates/memo.xlsx", "kind": "template",
                "source_session_id": "A", "source_input": "blank.xlsx"}
        self.assertEqual(_files([item], source)[item["path"]], original)
        with self.assertRaises(ValueError):
            _files([{**item, "content": "unverified bytes"}], source)

    def test_repair_receives_cited_trace_for_trigger(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "observations.json").write_text(json.dumps({"evidence": {"trace:19": "specific defect",
                "trace:24": "unrelated text"}, "errors": []}), encoding="utf-8")
            (p / "review.json").write_text('{"citations":{"resource_valid":["trace:19"]}}', encoding="utf-8")
            pair = {"task_id": "case", "task": {"prompt": "Review memo"}, "skill": {"evidence_dir": tmp}, "direct": {}}
            feedback = _revision_feedback({"issues": [{"task_id": "case", "issue": "recheck"}], "pairs": [pair]})
            self.assertEqual(feedback["cases"][0]["skill"]["observations"], {"trace:19": "specific defect"})

    def test_moved_intact_cache_reused_missing_or_changed_evidence_retried(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "work"
            candidate = base / "candidates" / "wf-001"
            candidate.mkdir(parents=True)
            (candidate / "SKILL.md").write_text("Memo", encoding="utf-8")
            package = {"alignment": {"s1": [{"session_id": "A"}]}, "records": {"s1": [{"session_id": "A"}]},
                       "steps": [{"id": "s1", "uses": []}]}
            calls = []
            def actor(task, skill, settings, run):
                calls.append(1)
                (run / "observations.json").write_text('{"ok":true}', encoding="utf-8")
                return {"delivery_passed": True, "resource_valid": True, "reused": True,
                        "evidence": ["observations.json"]}
            def check():
                return check_version(actor, {}, {"available": True}, [{"id": "A", "inputs": {}, "prompt": "Memo"}],
                    base / "candidates/wf-001", package, base / "construction/state.json", base / "source-checks")
            self.assertTrue(check()["checks_passed"])
            moved = base.with_name("moved")
            shutil.move(base, moved)
            base = moved
            result = check()
            self.assertEqual(len(calls), 1)
            (Path(result["checks"][0]["evidence_dir"]) / "observations.json").unlink()
            result = check()
            self.assertEqual(len(calls), 2)
            (Path(result["checks"][0]["evidence_dir"]) / "check.json").write_text("{}", encoding="utf-8")
            self.assertTrue(check()["checks_passed"])
            self.assertEqual(len(calls), 3)
