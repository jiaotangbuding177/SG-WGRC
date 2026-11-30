"""Replay the archived contract skill build, revision and local resource checks.

Run `python examples/replay.py` from the checkout, or pass `--output NEW_DIR`
to keep both skill versions and check outputs. Uses only published source
excerpts, archived Codex answers and the current SG-WGRC builder.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.build import construct, organize


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(filename):
    return {r["id"]: r for r in map(json.loads, (ROOT / "data" / filename).read_text(encoding="utf-8").splitlines())}


def verify(value, expected, label):
    if value != expected:
        raise ValueError(f"Replay mismatch: {label}")


def record_digest(record, keys):
    raw = json.dumps({k: record[k] for k in keys}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(raw.encode("utf-8")).hexdigest()


def package_digest(folder):
    return {p.relative_to(folder).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob("*") if p.is_file()}


def replay(work):
    archive = read(ROOT / "examples" / "contract_replay.json")
    history = records("sessions.jsonl")
    sessions = [history[s] for s in archive["source_record_sha256"]]
    for row in sessions:
        verify(record_digest(row, ("id", "turns", "inputs")), archive["source_record_sha256"][row["id"]], row["id"])
    feedback = archive["feedback"]
    issue = feedback["issues"][0]
    trigger = records("heldout.jsonl")[issue["task_id"]]
    verify(record_digest(trigger, ("id", "prompt", "inputs", "deliverables")), archive["trigger_record_sha256"], trigger["id"])
    if issue["triggering_input"] not in trigger["inputs"]["inputs/contract_excerpt.txt"]:
        raise ValueError("Archived revision issue does not quote the published triggering input")

    responses = iter(archive["responses"])
    def recorded_answer(stage, instructions, payload):
        record = next(responses, None)
        if record is None or record["stage"] != stage:
            raise ValueError(f"No archived answer for {stage} at this point in the build")
        if "source" in record:
            session = payload["session"]
            verify(session.get("session_id", session.get("id")), record["source"], stage)
        if stage == "revise":
            verify(payload["trial_feedback"]["issues"], feedback["issues"], "revision trigger")
        return record["answer"]

    workflows = organize(sessions, recorded_answer)
    verify([w["id"] for w in workflows], ["wf-001"], "workflow")
    workflow = workflows[0]
    initial, revised = work / "initial" / workflow["id"], work / "revised" / workflow["id"]
    generated = construct(workflow, sessions, recorded_answer, initial,
                          available_tools_and_dependencies=archive["initial_tools"])
    verify(package_digest(initial), archive["package_sha256"]["initial"], "initial package bytes")
    construct(workflow, sessions, recorded_answer, revised, previous=generated, feedback=feedback,
              available_tools_and_dependencies=archive["revision_tools"])
    verify(next(responses, None), None, "all archived answers consumed")
    actual = package_digest(revised)
    verify(actual, archive["package_sha256"]["revised"], "revised package bytes")
    verify(actual, package_digest(ROOT / "examples" / "skills" / workflow["id"]), "shipped demonstration skill")

    source_rows = {**{s["id"]: s for s in sessions}, trigger["id"]: trigger}
    checks = []
    for test in archive["resource_checks"]:
        folder = work / "checks" / test["source"]
        folder.mkdir(parents=True)
        excerpt = source_rows[test["source"]]["inputs"][test["input"]]
        (folder / "contract.txt").write_text(excerpt, encoding="utf-8", newline="")
        subprocess.run([sys.executable, "-B", str(revised / "resources/scripts/locate.py"),
                        "--term", test["term"], "--out", "matches.json", "contract.txt"], cwd=folder, check=True)
        report = read(folder / "matches.json")
        expected = {"paragraph": test["paragraph"], "matched": [test["term"]],
                    "text": excerpt.strip().split("\n\n")[test["paragraph"] - 1]}
        verify(report, {"sources": [{"source": "contract.txt", "hits": [expected]}], "not_found": []}, test["source"])
        checks.append({"source": test["source"], "matched_paragraph": test["paragraph"]})
    return {"executor": "offline Codex-answer replay", "answers_replayed": len(archive["responses"]),
            "package_hashes_verified": archive["package_sha256"], "locator_checks": checks, "admission": "unverified"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for the regenerated packages and check outputs")
    output = parser.parse_args().output
    if output is not None:
        output = output.resolve()
        if output.exists():
            parser.error("--output must be a new directory")
        output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent if output else None) as tmp:
        work = Path(tmp).resolve() / "replay"
        work.mkdir()
        result = replay(work)
        if output is not None:
            work.rename(output)
    print(json.dumps(result, indent=2))
