"""Exercise the adapter through the native paired runner, without a model or Docker."""
import json
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from method_pipeline import NativeMethods, execution_edits, file_hash
from replay_native_review import replay


NATIVE = next(r for p in Path(__file__).resolve().parents for r in (p,p/"SG-WGRC") if (r/"pipeline/actor.py").is_file())
sys.path.insert(0, str(NATIVE))
from pipeline.validate import validate


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class NativeIntegration(unittest.TestCase):
    def test_auto_groups_by_evidence_and_keeps_unreviewed_pairs_open(self):
        data = json.loads(Path(__file__).with_name("merge_example.json").read_text(encoding="utf-8"))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            def no_decisions(stage, instructions, payload):
                self.assertEqual(stage, "verify-route-pairs")
                return {"pairs": []}
            methods = NativeMethods(max_semantic_pairs=1)
            grouped = methods.group_builder(no_decisions, data["sessions"], root)
            with self.assertRaisesRegex(RuntimeError, "unreviewed"):
                grouped("group", "", data)
            audit = json.loads((root / "method-grouping.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["new_pairs_requested"], 1)
            self.assertEqual(audit["invalid_pairs"], 1)
            self.assertEqual(audit["reviewed_pairs"], 0)
            self.assertEqual(audit["pairs"][0]["verdict"], "invalid_review")
            coding = root / "annotations.json"
            save(coding, data["annotations"])
            strict = NativeMethods(annotations=coding)
            self.assertEqual(strict.group_mode, "sparse")
            grouped = strict.group_builder(no_decisions, data["sessions"], root)
            self.assertEqual(grouped("group", "", data)["groups"], [{"members": ["i1","i2"]}, {"members": ["i3"]}])

    def test_recover_resumes_only_identical_requests(self):
        with TemporaryDirectory() as temp:
            groups = NativeMethods()
            calls = []
            def recover(stage, instructions, payload):
                calls.append(stage)
                return {"instances": [{"goal": "compare", "operations": ["count"], "turn_ids": ["m1"]}]}
            recover.model = "fixed-example"
            source = {"id": "e1", "turns": [{"id":"m1","content":"count material"}]}
            builder = groups.group_builder(recover, [source], Path(temp))
            expected = builder("recover", "original", {"session": source})
            restarted = groups.group_builder(recover, [source], Path(temp))
            self.assertEqual(restarted("recover", "original", {"session": source}), expected)
            self.assertEqual(len(calls), 1)
            restarted("recover", "revised", {"session": source})
            self.assertEqual(len(calls), 2)

    def test_cost_failure_targets_only_the_verified_resource(self):
        path = "resources/scripts/calc.py"
        package = {"metadata": {"when_to_use": "calculate"}, "steps": [{"id":"s1", "uses":[{"path": path}]}]}
        review = {"decision": "revise", "pairs":[{"task_id":"task", "skill": {}}], "candidate_files":{path:"sha"},
                  "issues":[{"task_id":"task", "paired_cost":{"metric":"calls"}}]}
        scope = {"paths":[path], "step_ids":[], "metadata_fields":[]}
        fault = {"kind":"resource_repaired_and_retried","component":{"path":path},"confidence":"observed",
                 "evidence":["skill/main:11","skill/main:14","skill/main:16"], "edit_scope":scope}
        report = {"task_id":"task","comparability":True,"findings":[fault]}
        edits = execution_edits(review, package, [report])
        self.assertEqual(len(edits), 1)
        self.assertEqual(execution_edits(review, package, [dict(report, comparability=None)]), [])
        self.assertEqual(execution_edits(dict(review,decision="admit"), package, [report]), [])
        plan = {"items":[], "execution_edits":edits}
        with TemporaryDirectory() as temp:
            before, after = (Path(temp) / k for k in ("before","after"))
            for folder, content in ((before,"old"), (after,"fixed")):
                resource = folder / path
                resource.parent.mkdir(parents=True)
                resource.write_text(content)
            NativeMethods.check_change(package, package, before, after, plan)
            with self.assertRaisesRegex(ValueError, "metadata"):
                NativeMethods.check_change(package, dict(package,metadata={"when_to_use":"any"}), before, after, plan)
            (after / "extra.txt").write_text("unrelated")
            with self.assertRaisesRegex(ValueError, "unbound resource"):
                NativeMethods.check_change(package, package, before, after, plan)

    def test_declined_csv_route_has_a_scoped_edit_only_with_evidenced_missing_input(self):
        from pipeline import actor
        from pipeline.validate import _files, _review
        path = "resources/scripts/calc.py"
        contract = {"steps":[{"id":"s1","uses":[{"path":path}]}]}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            candidate = root/"v0"/"candidate"
            (candidate/path).parent.mkdir(parents=True)
            (candidate/path).write_text("pass", encoding="utf8")
            attempt = 0
            def trial(columns, line, *, fallback=False, metadata="", swapped=False):
                nonlocal attempt
                attempt += 1
                evidence_root = root/f"attempt-{attempt}"
                body = ('---\nname: wf-001\ndescription: Calculate\n---\n# Calculate\n'+metadata+
                        '\n## Workflow\n### 1. Calculate\nInput: CSV; required column "rate"\n'
                        f'- [{path}]({path}): run the calculation\n')
                if fallback:
                    body += 'If missing, use the alternate calculation.\n'
                (candidate/"SKILL.md").write_text(body,encoding="utf8")
                task = {"id":"T", "split":"evolution", "prompt":"Calculate",
                        "deliverables":[], "inputs":{"one.csv":columns+"\n1,2\n"}}
                pair = {"task_id":"T","task":task}
                for arm in ("skill","direct"):
                    folder = evidence_root/arm
                    ws = folder/"workspace"
                    ws.mkdir(parents=True,exist_ok=True)
                    save(folder/"request.json", actor._stage(task,candidate if arm=="skill" else None,ws))
                    save(folder/"executor.json", {"image_id":"changed" if swapped and arm=="skill" else "fixed"})
                    pair[arm] = {"evidence_dir":str(folder),"delivery_passed":True,"resource_valid":True,
                                 "usage_complete":True,"calls":4,"tokens":100,"reused":False,
                                 "evidence":["execution.json"],"library_usage":{}}
                read = {"type":"toolCall","name":"read","id":"read-1",
                        "arguments":{"path":"/workspace/skills/wf-001/SKILL.md"}}
                rows = [{"role":"assistant","content":[read]},
                        {"role":"toolResult","toolCallId":"read-1","isError":False,
                         "details":{"exitCode":0},"content":[{"type":"text","text":body}]},
                        {"role":"assistant","content":[{"type":"text","text":line}]}]
                p = evidence_root/"skill/openclaw_transport/session_events.jsonl"
                p.parent.mkdir(exist_ok=True)
                p.write_text("".join(json.dumps({"message":r})+"\n" for r in rows),encoding="utf8")
                review = _review([pair])
                review.update(version=0, run_dir=str(root), candidate_files=_files(candidate))
                NativeMethods(native_repo=NATIVE).review_hook("wf-001",lambda:contract)(review)
                return [r["edit_scope"] for r in review["revision_plan"]["execution_edits"]]
            route = '输入缺少列“rate”，我不用这个技能。'
            resource = '输入缺少列“rate”，不运行 calc.py。'
            self.assertEqual(trial("date,sum",route),[{"paths":[],"step_ids":[],"metadata_fields":["when_to_use"]}])
            self.assertEqual(trial("date,sum",resource),[{"paths":[],"step_ids":["s1"],"metadata_fields":[]}])
            for values, text, options in [
                ("date,rate",route,{}),("date,sum",route,{"fallback":True}),
                ("date,sum",route,{"swapped":True}),("date,sum",route,{"metadata":"requires rate"}),
                ("date,sum",'我不用这个技能。',{}),("date,sum",'如果输入缺少列“rate”，我不用这个技能。',{})]:
                self.assertEqual(trial(values,text,**options),[])

    def run_versions(self, *, omit_item=False, missing_arm=None):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            candidate = root / "wf-001"
            candidate.mkdir()
            heading = "---\nname: wf-001\n---\n## Workflow\n### 1. "
            (candidate / "SKILL.md").write_text(heading + "old", encoding="utf-8")
            audit = root / "audit"
            task = {"id": "example", "prompt": "Copy A and B", "split": "evolution",
                    "inputs": {}, "deliverables": ["output.txt"]}
            criteria = [{"id": k, "full": "Copy " + k, "weight": 1, "floor": 1} for k in ["A", "B"]]
            save(audit / "rubric.json", {"frozen_tasks": {"example": {
                "prompt_sha256": sha256(task["prompt"].encode()).hexdigest(), "criteria": criteria}}})
            package = {"steps": [{"id": "s1", "uses": []}]}
            hook = NativeMethods(audit_dir=audit).review_hook("wf-001", lambda: package)

            def actor(item, skill, settings, folder):
                payload = "AB" if skill is None else (
                    "B" if (skill / "SKILL.md").read_text("utf-8").endswith("old") else "A")
                output = folder / "workspace/outputs/output.txt"
                output.parent.mkdir(parents=True)
                output.write_text(payload, encoding="utf-8")
                save(folder / "delivery-checks.json", {"files": {"output.txt": {"status": "passed"}}})
                return {"delivery_passed": True, "resource_valid": True, "reused": skill is not None,
                        "evidence": ["delivery-checks.json"], "usage_complete": True,
                        "calls": 2 if skill is None else 1, "tokens": 100 if skill is None else 40}

            def measured(review):
                pair = review["pairs"][0]
                runs = {a: Path(pair[a]["evidence_dir"]) for a in ("direct", "skill")}
                outputs = {a: p / "workspace/outputs/output.txt" for a, p in runs.items()}
                refs = {a: a + "/workspace/outputs/output.txt" for a in runs}
                rows = []
                for c in criteria[:1] if omit_item else criteria:
                    k = c["id"]
                    skill = int(k in outputs["skill"].read_text())
                    rows.append({"task_id": task["id"], "item_id": k, "requirement": c["full"],
                                 "weight": 1, "floor": c["floor"], "direct": int(k in outputs["direct"].read_text()),
                                 "skill": skill, "evidence": [v for arm, v in refs.items() if arm != missing_arm],
                                 "chain": [{"step": "s1", "status": "pass" if skill else "fail",
                                            "evidence": [refs["skill"]]}]})
                save(audit / "wf-001" / f"v{review['version']}.json", {
                    "candidate_files": review["candidate_files"], "rubric_sha256": file_hash(audit / "rubric.json"),
                    "receipt_sha256": {"example": {a: file_hash(p / "trial-receipt.json") for a, p in runs.items()}},
                    "artifact_sha256": {"example": {a: {"output.txt": file_hash(p)} for a, p in outputs.items()}},
                    "evidence_sha256": {"example": {refs[a]: file_hash(p) for a, p in outputs.items()}}, "items": rows})
                hook(review)

            def revise(old, feedback, new):
                self.assertEqual(feedback["revision_plan"]["items"][1]["candidate_steps"], ["s1"])
                new.mkdir(parents=True)
                (new / "SKILL.md").write_text(heading + "new", encoding="utf-8")
                return {"checks_passed": True, "evidence": ["controlled recheck"]}

            report = validate(candidate, [task], actor=actor, revise=revise, settings={},
                              out=root / "paired", library=root / "library", review_hook=measured, max_revisions=1)
            offline = replay(Path(report["run_dir"]), NativeMethods(audit_dir=audit))
            self.assertEqual(offline["versions"][-1].get("item_regression"), report.get("item_regression"))
            if omit_item or missing_arm:
                self.assertEqual(offline["versions"][-1]["decision"], "pending")
            self.assertFalse((root / "library/wf-001").exists())
            return report

    def test_changed_item_fails_even_when_native_cost_and_delivery_pass(self):
        result = self.run_versions()
        self.assertEqual(result["decision"], "reject")
        self.assertEqual(result["item_regression"][0]["regressions"][0]["item_id"], "B")

    def test_missing_protected_item_holds_admission(self):
        result = self.run_versions(omit_item=True)
        self.assertEqual(result["decision"], "pending")
        self.assertIn("Missing, duplicated or extra", result["reasons"][-1])

    def test_each_score_needs_evidence_from_its_own_arm(self):
        result = self.run_versions(missing_arm="direct")
        self.assertEqual(result["decision"], "pending")
        self.assertIn("Missing score evidence from the direct arm", result["reasons"][-1])

    def test_unscored_previous_version_cannot_be_skipped_in_replay(self):
        workflow = {"steps": [{"id": "s1", "uses": []}]}
        hook = NativeMethods(audit_dir=Path("audit")).review_hook("wf-001", lambda: workflow)
        item = {"task_id": "example", "item_id": "A", "direct": 1, "skill": 1,
                "evidence": ["direct/output.txt", "skill/output.txt"]}
        pair = {"task_id": "example", "task": {"deliverables": []}, "direct": {}, "skill": {}}
        with patch("method_pipeline.scored_items", side_effect=[ValueError("Missing v0 audit"), ("frozen", [item])]):
            for v in range(2):
                review = {"version": v, "pairs": [pair], "decision": "admit", "reasons": [], "issues": []}
                hook(review)
                self.assertEqual(review["decision"], "pending")
            self.assertIn("prior versions: [0]", review["reasons"][-1])


if __name__ == "__main__":
    unittest.main()
