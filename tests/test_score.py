"""Offline test of blind CHECK aggregation using a fixed fake reviewer."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pipeline.model import save
from pipeline.score import _aggregate, _assess, _packet, _sha, score_run


class ScoreTests(unittest.TestCase):
    def test_trusted_absence_and_weighted_result(self):
        data = Path(__file__).resolve().parents[1] / "data"
        rubric = next(json.loads(s) for s in (data / "rubrics.jsonl").read_text(encoding="utf-8").splitlines()
                      if json.loads(s)["task_id"] == "T0151")
        task = next(json.loads(s) for s in (data / "test.jsonl").read_text(encoding="utf-8").splitlines()
                    if json.loads(s)["id"] == "T0151")
        record = {"deliverables": [{"filename": v, "present": False} for v in task["deliverables"]]}
        with TemporaryDirectory() as temporary:
            case = Path(temporary)
            packet, states = _packet(task, rubric, case, record, [])
            item = rubric["items"][0]
            absence = {"reason": "Required object absent", "score": 0, "citations": [
                {"id": "inventory:" + item["deliverables"][0], "locator": "inventory slot", "quote": "absent"}]}
            self.assertIsNone(_assess(item, absence, packet, states)["score"])
            save(case / "openclaw_transport/host_receipt.json", {"status": "completed"})
            packet, states = _packet(task, rubric, case, record, [])
            self.assertEqual(_assess(item, absence, packet, states)["score"], 0)
        grades = [{"item_id": x["item_id"], "score": 0.5 if x["dimension"] == "D2" else 1}
                  for x in rubric["items"]]
        dimensions, total = _aggregate(rubric, grades)
        self.assertEqual(dimensions["D2"], 50)
        self.assertEqual(total, 90)

    def test_two_reviews_and_observation_gate(self):
        data = Path(__file__).resolve().parents[1] / "data"
        task = next(json.loads(s) for s in (data / "test.jsonl").read_text(encoding="utf-8").splitlines()
                    if json.loads(s)["id"] == "T0151")
        with TemporaryDirectory() as temp:
            run = Path(temp)
            save(run / "protocol.json", {"tasks": [task]})
            jobs = []
            for arm in ("direct", "skill"):
                case = run / "task-0001" / arm
                rows = []
                for filename in task["deliverables"]:
                    p = case / "workspace" / "outputs" / filename
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text("fixture", encoding="utf-8")
                    rows.append({"filename": filename, "present": True, "bytes": 7,
                                 "sha256": _sha(p.read_bytes())})
                save(case / "receipt.json", {"task_id": task["id"], "arm": arm, "deliverables": rows})
                jobs.append({"task_id": task["id"], "arm": arm,
                             "receipt": (case / "receipt.json").relative_to(run).as_posix()})
            save(run / "results.json", {"results": jobs})
            packets = []

            def factory(log_dir):
                def ask(stage, instructions, packet):
                    self.assertNotIn("arm", packet)
                    self.assertNotIn("library_usage", packet)
                    packets.append(packet)
                    judgments = []
                    for rule in packet["rubric"]["items"]:
                        keys = [k for k, v in packet["evidence"].items()
                                if v["file"] in rule["deliverables"] and v["mode"] == "text"]
                        judgments.append({"item_id": rule["item_id"], "score": 1, "reason": "Fixture only",
                                          "citations": [{"id": k, "quote": "fixture", "locator": "line 1"} for k in keys]})
                    return {"items": judgments}
                return ask

            result = score_run(run, data / "rubrics.jsonl", judge_factory=factory)
            self.assertEqual(len(packets), 4)
            self.assertEqual(packets[0], packets[1])
            self.assertEqual(packets[2], packets[3])
            for record in result["results"]:
                self.assertIsNone(record["Q"])
                self.assertEqual(record["dimensions"]["D1"], 100)
                self.assertIsNone(record["dimensions"]["D5"])
                self.assertEqual(record["unknown_items"], 1)
                checks = Path(result["directory"]) / record["case"] / "check" / "scores.json"
                self.assertTrue(checks.is_file())

    def test_cross_artifact_rule(self):
        item = {"item_id": "x", "deliverables": ["one", "two"], "evidence_modes": ["output_text"],
                "canonical_artifact_dependency": {"mode": "EXPLICIT_ALL_REQUIRED_COMPARISON",
                                                   "required_deliverables": ["one", "two"]}}
        packet = {"evidence": {"A": {"file": "one", "text": "value", "mode": "text"}}}
        positive = {"reason": "Both sides agree", "score": 1,
                    "citations": [{"id":"A", "locator":"1", "quote":"value"}]}
        for side, expected in (("absent",0),("unavailable",None),("present",None)):
            result = _assess(item, positive, packet, {"one":"present", "two":side})
            self.assertEqual(result["score"],expected)
