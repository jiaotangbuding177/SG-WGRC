"""Regression fixtures exercise trace interpretation; they are not business trial outcomes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from diagnose_pair import diagnose, diagnose_native_pair


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf8")


class TraceTests(unittest.TestCase):
    def test_decline_branches_and_read_only(self):
        decline = dict(kind="decline", ref="skill/main:7")
        pair = dict(task_id="S", comparable=None, direct={}, skill={"events": [decline]})
        self.assertEqual(diagnose(pair)["findings"][0]["kind"], "declared_nonuse")
        pair["skill"]["events"].append(dict(kind="branch_allowed", ref="branch#2", covers_ref=decline["ref"]))
        self.assertEqual(diagnose(pair)["findings"][0]["kind"], "permitted_fallback")
        pair["skill"] = dict(visible=True, events=[])
        self.assertEqual(diagnose(pair)["findings"][0]["kind"], "no_confirmed_read")

    def test_missing_input_and_allowed_fallback(self):
        first = dict(kind="decline",ref="skill/main:4")
        proof = dict(kind="verified_missing_precondition",ref="verification#missing-column",
                     input_ref="input#columns",condition_ref="SKILL.md#step2",scope="step",covers_ref=first["ref"])
        pair = dict(task_id="S",direct={},skill={"events":[first,proof]})
        strong = diagnose(pair)["findings"][0]
        self.assertEqual(strong["component"], "SKILL.md#step2")
        self.assertEqual(strong["kind"],"verified_missing_precondition")
        del proof["input_ref"]
        self.assertEqual(diagnose(pair)["findings"][0]["kind"], "declared_nonuse")

    def test_rereads_unknown_rationale(self):
        pair = dict(task_id="S",comparable=True,direct={"metrics":{"calls":4}},
                    skill={"metrics":{"calls":5},"events":[
                        dict(kind="read_resource",path="resources/ref.txt",status="ok",ref="read1"),
                        dict(kind="read_resource",path="resources/ref.txt",status="ok",ref="read2"),
                        dict(kind="alternative_action",step_ref="SKILL.md#11",read_ref="read-one",ref="action#3")]})
        found = {f["kind"]:f for f in diagnose(pair)["findings"]}
        self.assertEqual(found["observed_route_divergence"]["confidence"], "needs_evidence")
        self.assertEqual(found["repeated_resource_access"]["linked_model_calls"], [])

    def test_no_chain_across_sessions(self):
        events = [dict(kind="run", ref="a1", status="failed", session="a", path="s.py"),
                  dict(kind="edit", ref="b1", status="ok", session="b", path="s.py"),
                  dict(kind="run", ref="b2", status="ok", session="b", path="s.py")]
        report = diagnose(dict(task_id="S", comparable=True, direct={}, skill={"events":events}))
        self.assertEqual([f["kind"] for f in report["findings"]], ["resource_failure"])

    def test_decline_then_actual_use(self):
        declared = dict(kind="decline",ref="say",path="resources/scripts/a.py")
        run = dict(kind="run",ref="run",path="resources/scripts/a.py",status="ok")
        def diagnosis(actions):
            return diagnose(dict(task_id="S",direct={},skill={"events":actions}))["findings"][0]
        result = diagnosis([declared,run])
        self.assertEqual(result["kind"],"nonuse_then_resource_use")
        self.assertEqual(result["evidence"],["say","run"])
        for other in (dict(run,path="resources/scripts/b.py"),dict(run,status="failed"),dict(run,session="child")):
            self.assertEqual(diagnosis([declared,other])["kind"],"declared_resource_nonuse")
        self.assertEqual(diagnosis([run,declared])["kind"],"declared_resource_nonuse")

    def test_interleaved_invocations_and_edit_target(self):
        path = "resources/scripts/calc.py"
        def run(sig,which,file):
            return dict(kind="run",path=path,invocation_sig=sig,working_file=file,
                        ref=sig+which+file,status=which,internal_traceback=True,exception_type="NameError")
        a,b = run("a","failed","original"),run("b","failed","original")
        wrong = dict(kind="edit",ref="edit:wrong",path=path,status="ok",working_file="other-copy")
        ok_b = run("b","ok","original")
        ok_a = dict(run("a","ok","right-copy"),copy_ancestors=["original"])
        right = dict(wrong,ref="edit:right",working_file="right-copy")
        pair = dict(task_id="S",comparable=True,verified_paths=[path],direct={},
                    skill={"events":[a,b,wrong,ok_b,right,ok_a]})
        findings = diagnose(pair)["findings"]
        self.assertEqual([f["kind"] for f in findings],["resource_retry_succeeded","resource_repaired_and_retried"])
        self.assertEqual(findings[0]["evidence"],[b["ref"],ok_b["ref"]])
        self.assertEqual(findings[1]["evidence"],[a["ref"],right["ref"],ok_a["ref"]])
        self.assertNotIn("edit_scope",findings[0])

    def test_shared_or_data_condition_blocks_edit(self):
        p = "resources/scripts/calc.py"
        started = dict(kind="run",ref="s1",path=p,working_file="w",status="failed",invocation_sig="args",
                       internal_traceback=True,exception_type="NameError",error_signature="err")
        edit = dict(kind="edit",ref="s2",path=p,working_file="w",status="ok")
        done = dict(kind="run",ref="s3",path=p,working_file="w",status="ok",invocation_sig="args")
        d = dict(kind="tool_error",status="failed",error_signature="err",ref="d1")
        pair = dict(task_id="S",comparable=True,verified_paths=[p],skill={"events":[started,edit,done]},
                    direct={"events":[d]})
        self.assertFalse(any("edit_scope" in r for r in diagnose(pair)["findings"]))
        pair["direct"] = {}
        started["exception_type"] = "KeyError"
        self.assertEqual(diagnose(pair)["findings"][0]["kind"],"resource_retry_after_edit_cause_unverified")

    def test_failure_shared_and_incomplete_cost(self):
        err = dict(kind="tool_error", tool="exec", status="failed", error_signature="same")
        pair = dict(task_id="S", comparable=None, direct={"events":[dict(err, ref="direct#1")]},
                    skill={"events":[dict(err,ref="skill#1")]})
        out = diagnose(pair)
        self.assertEqual(out["findings"][0]["kind"], "shared_tool_failure")
        self.assertIsNone(out["admission_signals"]["calls"]["meets_target"])

    def test_native_pair(self):
        repo = next(r for p in Path(__file__).resolve().parents for r in (p,p/"SG-WGRC") if (r/"pipeline/actor.py").is_file())
        from sys import path as py_path
        py_path.insert(0, str(repo))
        from pipeline import actor
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            package = root/"candidate"
            script = "resources/scripts/fit.py"
            (package/script).parent.mkdir(parents=True)
            (package/script).write_text("print(x)")
            (package/"SKILL.md").write_text("---\nname: demo\ndescription: Demo\n---\n## Run\n"+script)
            task = dict(id="S", split="evolution", prompt="demo", deliverables=["out.txt"], inputs={"one.txt":"one"})
            pair = dict(task_id="S",task=task)
            paths = ["/workspace/skills/demo/"+script, "/workspace/work.py"]
            for arm in ("direct","skill"):
                folder = root/arm
                ws = folder/"workspace"
                ws.mkdir(parents=True)
                mounted = package if arm == "skill" else None
                save(folder/"request.json", actor._stage(task, mounted, ws))
                save(folder/"executor.json", dict(image_id="pinned", model={"model":"m"}, limits={}))
                record = dict(evidence_dir=str(folder), usage_complete=True, calls=8 if mounted else 4,
                              tokens=80 if mounted else 60, delivery_passed=True, library_usage={})
                pair[arm] = record
            def tool(i, name, args, code, text):
                return [
                    {"message":{"role":"assistant","content":[{"type":"toolCall","id":i,"name":name,"arguments":args}]}},
                    {"message":{"role":"toolResult","toolCallId":i,"isError":bool(code),"details":{"exitCode":code},
                                "content":[{"type":"text","text":text}]}}]
            ops = [("t1","exec",{"command":"python "+paths[0]+" --in one"},1,
                    'Traceback:\n  File "'+paths[0]+'", line 1\nNameError: x'),
                   ("t2","exec",{"command":"cp "+" ".join(paths)},0,""),
                   ("t3","edit",{"path":paths[1],"newText":"x=1"},0,""),
                   ("t4","exec",{"command":"python "+paths[1]+" --in one"},0,"")]
            native = root/"skill"/"openclaw_transport"/"session_events.jsonl"
            native.parent.mkdir()
            def write_trace():
                native.write_text("".join(json.dumps(e)+"\n" for op in ops for e in tool(*op)), encoding="utf8")
            write_trace()
            for index, ids in enumerate([["t1","t2"],["t3"],["t4"]],1):
                folder = root/"skill"/"model_http"/str(index)
                save(folder/"receipt.json", dict(status="COMPLETE",http_status=200))
                save(folder/"response.raw.json", {"choices":[{"message":{"tool_calls":[{"id":k} for k in ids]}}]})
            report = diagnose_native_pair(pair, package, repo, dict(skill=83,direct=91,floor=80))
            self.assertIs(report["comparability"], True)
            row = report["findings"][0]
            self.assertEqual(row["kind"], "resource_repaired_and_retried")
            self.assertEqual(row["linked_model_calls"], ["skill/1","skill/2","skill/3"])
            self.assertIn("skill/main:3+4", row["evidence"])
            self.assertEqual(row["edit_scope"]["paths"],[script])
            self.assertEqual(report["admission_signals"]["calls"]["delta"], 4)
            self.assertIs(report["admission_signals"]["quality"]["meets_target"], True)
            for guessed in ("unrelated prompt", task["prompt"]+"\n\nRequired delivery paths (one file per slot):\n/workspace/outputs/other.txt"):
                requests = {}
                for a in ("direct","skill"):
                    f = root/a/"request.json"
                    requests[a] = json.loads(f.read_text())
                    save(f, dict(requests[a],input=guessed))
                self.assertFalse(diagnose_native_pair(pair,package,repo)["comparability"])
                for a,request in requests.items():
                    save(root/a/"request.json", request)
            # Same basename and a changed argument provide weaker evidence.
            ops[-1] = ("t4","exec",{"command":"python "+paths[1]+" --in other"},0,"")
            write_trace()
            self.assertNotIn("edit_scope", diagnose_native_pair(pair, package, repo)["findings"][0])
            self.assertEqual(diagnose_native_pair(pair,package,repo)["findings"][0]["kind"],"resource_failure")
            # A different immutable executor image cancels paired attribution.
            save(root/"direct"/"executor.json",dict(image_id="different"))
            weak = diagnose_native_pair(pair, package, repo)
            self.assertIs(weak["comparability"], False)
            self.assertIsNone(weak["admission_signals"]["calls"]["delta"])

            # Track discourse in chronological order and keep a skipped script
            # distinct from a skipped workflow. Ignore hidden thinking blocks.
            full = (package/"SKILL.md").read_text()
            def say(t, kind="text"):
                return {"message":{"role":"assistant","content":[{"type":kind,"text":t}]}}
            read = tool("r1","read",{"path":"/workspace/skills/demo/SKILL.md"},0,full)
            other = tool("r2","read",{"path":"/workspace/skills/unrelated/SKILL.md"},0,"other")
            rows = [say("我不用这个技能。"), *read, say("如果缺列，我不用这个技能。"),
                    say("我不使用这个技能。","thinking"), say("当前输入缺列，我不走这个技能路线。"),
                    say("不运行 fit.py。"), *other, say("我不用这个技能。")]
            native.write_text("".join(json.dumps(e)+"\n" for e in rows),encoding="utf8")
            decoded = diagnose_native_pair(pair,package,repo)["findings"]
            declarations = [row for row in decoded if row["kind"].startswith("declared")]
            self.assertEqual([d["kind"] for d in declarations],["declared_nonuse","declared_resource_nonuse"])
            self.assertEqual(declarations[0]["evidence"],["skill/main:2+3","skill/main:6"])
            self.assertEqual(declarations[1]["component"]["path"],script)


if __name__ == "__main__":
    unittest.main()
