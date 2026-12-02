"""Rerun the two-arm decision on saved native receipts after item scores become available."""
import argparse
import json
from pathlib import Path
import re
import sys

from method_pipeline import NativeMethods, read


def packaged_workflow(folder):
    lines = (folder / "SKILL.md").read_text(encoding="utf-8-sig").splitlines()
    if not lines or lines[0] != "---":
        raise ValueError("Missing native skill metadata")
    header = lines[1:lines.index("---", 1)]
    key = next((line[6:] for line in header if line.startswith("name: ")), "")
    if not re.fullmatch(r"wf-[0-9]+", key):
        raise ValueError("Unexpected native workflow name")
    steps = []
    for line in lines[lines.index("## Workflow") + 1:]:
        match = re.match(r"^### (\d+)\. ", line)
        if match:
            if int(match[1]) != len(steps) + 1:
                raise ValueError("Invalid native step numbering")
            steps.append({"id": "s" + match[1], "uses": []})
        bound = re.match(r"^- \[([^\]]+)\]\(\1\): ", line)
        if bound:
            if not steps:
                raise ValueError("Resource binding before first step")
            steps[-1]["uses"].append({"path": bound[1]})
    return key, {"steps": steps}


def replay(run, methods):
    from pipeline.validate import _files, _review

    tasks = read(run / "protocol.json")["tasks"]
    previous = {}
    history = []
    hook = None
    for stage in sorted((p for p in run.iterdir() if re.fullmatch(r"v\d+", p.name) and
                         (p / "review.json").is_file()), key=lambda p: int(p.name[1:])):
        version = int(stage.name[1:])
        saved = read(stage / "review.json")
        files = _files(stage / "candidate")
        if (version != len(history) or saved["version"] != version or saved["candidate_files"] != files
                or read(stage / "files.json") != files):
            raise ValueError("Native version sequence or skill checksums differ from the saved review")
        key, package = packaged_workflow(stage / "candidate")
        if hook is None:
            expected = key
            hook = methods.review_hook(key, lambda: package)
        if key != expected or [p["task"] for p in saved["pairs"]] != tasks:
            raise ValueError("Workflow or paired task list changed between stages")
        for index, pair in enumerate(saved["pairs"]):
            if pair["task_id"] != (tasks[index].get("id") or tasks[index].get("task_id")):
                raise ValueError("Unmatched task in archived trial")
            for arm in ("direct", "skill"):
                if arm == "direct":
                    folder = run / "direct" / str(index)
                elif pair["unchanged_dependencies"]:
                    folder = previous[pair["task_id"]]
                else:
                    folder = stage / "trials" / str(index)
                    previous[pair["task_id"]] = folder
                if read(folder / "trial-receipt.json") != pair[arm]:
                    raise ValueError("Archived receipt differs from its version's paired review")
                pair[arm]["evidence_dir"] = str(folder.resolve())
        review = _review(saved["pairs"])
        review.update(version=version, candidate_files=files, run_dir=str(run.resolve()))
        hook(review)
        history.append({k: v for k, v in review.items() if k not in ("pairs", "candidate_files", "run_dir")})
    if not history:
        raise ValueError("Expected a native paired run with at least one vN/review.json")
    return {"scope": "offline decision replay on the supplied evidence", "workflow": expected, "versions": history}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pipeline-root", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--audit-dir", type=Path)
    cli.add_argument("--out", type=Path, help="New report path, outside the archived run")
    args = cli.parse_args()
    sys.path.insert(0, str(args.pipeline_root.resolve()))
    report = replay(args.run, NativeMethods(audit_dir=args.audit_dir, native_repo=args.pipeline_root.resolve()))
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        if args.out.resolve().is_relative_to(args.run.resolve()):
            cli.error("Write the new report outside the archived run")
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    else:
        print(text)
