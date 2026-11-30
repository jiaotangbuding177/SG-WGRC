"""Command-line entry point for the three SG-WGRC modules (Python 3.11+)."""
import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import tempfile

from pipeline.build import construct, organize, support_status
from pipeline.materials import assert_new_task, bind_inputs
from pipeline.model import Builder, save
from pipeline.validate import validate


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(data, filename):
    path = data / filename
    items = [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if not items:
        raise ValueError(f"{path} is empty")
    for record in items:
        record["inputs"] = bind_inputs(record["inputs"], data)
    return items


def material_name(name):
    path = PurePosixPath(name)
    return (name and not path.is_absolute() and "\\" not in name and ":" not in name
            and all(part not in ("", ".", "..") for part in name.split("/")))


def inspect_data(data):
    counts, seen, components = {}, set(), set()
    for file in ("sessions.jsonl", "heldout.jsonl", "test.jsonl"):
        entries = rows(data, file)
        for entry in entries:
            key = entry["id"]
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError(f"Duplicate or empty record ID in {file}: {key}")
            seen.add(key)
            expected = "test" if file == "test.jsonl" else "evolution"
            if entry.get("split") != expected:
                raise ValueError(f"{key}: expected {expected} in {file}")
            component = entry.get("component_id")
            if component and component in components:
                raise ValueError(f"Repeated source component: {component}")
            if component:
                components.add(component)
            inputs = entry["inputs"]
            if not all(material_name(k) for k in inputs):
                raise ValueError(f"{key}: invalid input filename")
            if file == "sessions.jsonl":
                turns = entry["turns"]
                if (not turns or len({t["id"] for t in turns}) != len(turns)
                        or not all(t["content"] and t["role"] for t in turns)):
                    raise ValueError(f"{key}: incomplete session")
            elif (not entry["prompt"] or not entry["deliverables"] or not
                  all(material_name(name) for name in entry["deliverables"])):
                raise ValueError(f"{key}: incomplete task")
        counts[file] = len(entries)
    return counts


def candidate_paths(work, key):
    legacy = work / "construction" / (key + ".json")
    base = work / "m1-m3-v2" if legacy.exists() and "alignment" not in read(legacy) else work
    return base / "candidates" / key, base / "construction" / (key + ".json")


def build_all(data, work, settings=None):
    from pipeline.actor import IMAGE, make_actor, native_environment
    from pipeline.build import InsufficientRecurrence

    settings = settings or {"image": IMAGE, "timeout": 1800, "max_calls": 96, "max_io_tokens": 16000000}
    source_file = data / "sessions.jsonl"
    sessions = rows(data, source_file.name)
    work.mkdir(parents=True, exist_ok=True)
    ask = Builder(Path(tempfile.mkdtemp(dir=work, prefix="builder-")))
    inventory = native_environment(settings)
    actor = make_actor(ask)
    registry = work / "workflows.json"
    digest = sha256(source_file.read_bytes()).hexdigest()
    if registry.exists():
        cached = read(registry)
        if cached["source_sha256"] != digest or cached["builder_model"] != ask.model:
            raise ValueError("Source data or builder model changed. Choose a new work directory.")
        workflows = cached["workflows"]
    else:
        workflows = organize(sessions, ask)
        save(registry, {"source_sha256": digest, "builder_model": ask.model, "workflows": workflows})
    statuses = {}
    for wf in workflows:
        path, state = candidate_paths(work, wf["id"])
        reason = support_status(wf, sessions)
        if reason:
            save(state, {"id": wf["id"], "status": "insufficient_recurrence", "reason": reason, "alignment": {}})
            statuses[wf["id"]] = "insufficient_recurrence"
            continue
        if state.exists() and (path / "SKILL.md").is_file():
            skill = read(state)
            if skill.get("status") == "insufficient_recurrence" or support_status(wf, sessions, skill):
                statuses[wf["id"]] = "insufficient_recurrence"
                continue
        else:
            with tempfile.TemporaryDirectory(dir=work) as scratch:
                staging = Path(scratch) / wf["id"]
                try:
                    skill = construct(wf, sessions, ask, staging, available_tools_and_dependencies=inventory)
                except InsufficientRecurrence as error:
                    save(state, {"id": wf["id"], "status": "insufficient_recurrence",
                                 "reason": str(error), "alignment": {}})
                    statuses[wf["id"]] = "insufficient_recurrence"
                    continue
                skill["construction_environment"] = inventory
                save(state, skill)
                path.parent.mkdir(parents=True, exist_ok=True)
                staging.rename(path)
        check = check_version(actor, settings, inventory, list(source_materials(wf, sessions)),
                              path, skill, state, work / "source-checks" / wf["id"])
        statuses[wf["id"]] = check["status"]
    return {"workflows": len(workflows), "resource_checks": statuses, "directory": str(work.resolve())}


def matches(ask, wf, pool):
    choices = {t["id"]: t for t in pool}
    response = ask("match", """Select every evolution task whose goal and main operations match
this workflow. Judge from the original request and requirements alone. Return
{"ids": ["exact id", "..."]} or {"ids": []}. Do not rewrite a task or guess its cost.""",
                   {"workflow": wf, "tasks": [{"id": t["id"], "prompt": t["prompt"],
                    "deliverables": t["deliverables"]} for t in pool]})
    ids = response["ids"]
    if not isinstance(ids, list) or len(set(ids)) != len(ids) or any(k not in choices for k in ids):
        raise ValueError("Invalid trial task selection")
    return [choices[k] for k in ids]


def source_materials(wf, sessions):
    support = {x["session_id"] for x in wf["support"]}
    for session in sessions:
        if session["id"] in support:
            used = {t for x in wf["support"] if x["session_id"] == session["id"] for t in x["turn_ids"]}
            yield {"id": session["id"], "inputs": session["inputs"], "prompt": "\n".join(
                t["content"] for t in session["turns"] if t["id"] in used and t["role"] == "user")}


def _source_proof(check):
    """Fingerprint the receipt, each cited evidence file, and the underlying observed artifacts."""
    from hashlib import file_digest
    run = check.parent.resolve()
    receipt = read(check)
    paths = {check}
    refs = receipt.get("evidence", [])
    if not isinstance(refs, list) or not refs:
        raise ValueError("Source receipt contains no evidence")
    optional = ["workspace/outputs", "openclaw_transport/session_events.jsonl",
                "openclaw_transport/skill_reads.json", "openclaw_transport/host_receipt.json"]
    if (run / "delivery-checks").is_dir() and any(p.is_file() for p in (run / "delivery-checks").rglob("*")):
        optional.append("delivery-checks")
    for name in [*refs, *(name for name in optional if (run / name).exists())]:
        if not isinstance(name, str) or not material_name(name.rstrip("/")):
            raise ValueError("Unexpected source proof path")
        path = run / name
        if path.resolve() != path or not path.exists():
            raise ValueError(f"Missing or redirected source proof: {name}")
        children = list(path.rglob("*")) if path.is_dir() else [path]
        if any(p.resolve() != p for p in children):
            raise ValueError("Source proof contains a redirected path")
        observed = [p for p in children if p.is_file()]
        if not observed:
            raise ValueError(f"Source evidence directory is empty: {name}")
        paths.update(observed)
    proofs = {}
    for path in sorted(paths):
        with path.open("rb") as stream:
            proofs[path.relative_to(run).as_posix()] = file_digest(stream, "sha256").hexdigest()
    return proofs


def resource_checks(actor, settings, materials, candidate, package, folder, *, relative_to=None):
    import os
    relative_to = Path(relative_to or folder).resolve()
    receipts = []
    source_ids = {r["session_id"] for records in package["alignment"].values() for r in records}
    for index, item in enumerate(materials):
        evidenced = {step for step, records in package["records"].items()
                     if any(r["session_id"] == item["id"] for r in records)}
        if item["id"] in source_ids and not evidenced:
            continue
        paths = sorted({use["path"] for step in package["steps"]
                        if not evidenced or step["id"] in evidenced for use in step["uses"]})
        task = {"id": f"check-{index+1}", "split": "evolution", "inputs": item["inputs"],
                "deliverables": ["resource-check.json"], "check_resources": paths,
                "prompt": "Test this skill's resources on the following source material. Exercise each "
                "applicable program, template and reference through its documented step. Inspect the "
                "actual outputs. Write resource-check.json listing each path, input, invocation or use, "
                "expected and observed outputs, and any defect or unsupported condition. "
                "Document missing inputs. Never invent a successful check.\nSource request:\n" + item["prompt"]}
        run = folder / str(index)
        run.mkdir(parents=True)
        try:
            receipt = actor(task, candidate, settings, run)
        except Exception as error:
            receipt = {"execution_error": str(error), "delivery_passed": None, "reused": None,
                       "resource_valid": None, "usage_complete": False}
        save(run / "check.json", receipt)
        check = (run / "check.json").resolve()
        try:
            proofs = _source_proof(check)
        except (OSError, ValueError):
            proofs = {}
        receipts.append({"material": item["id"], "receipt": receipt, "inputs": _source_input_view(item),
                         "path": Path(os.path.relpath(check, relative_to)).as_posix(), "sha256": proofs})
    passed = bool(receipts) and all(r["receipt"].get("delivery_passed") is True
                                    and r["receipt"].get("resource_valid") is True
                                    and r["receipt"].get("reused") is True
                                    and r["sha256"] for r in receipts)
    failed = any(row["receipt"].get(k) is False for row in receipts
                 for k in ("delivery_passed", "resource_valid", "reused"))
    return {"status": "passed" if passed else "failed" if failed else "pending",
            "checks_passed": True if passed else False if failed else None,
            "evidence": [r["path"] for r in receipts], "checks": receipts}


def _source_input_view(item):
    from pipeline.build import _material_view
    return {"prompt": item["prompt"], "inputs": _material_view(item["inputs"])}


def check_version(actor, settings, inventory, materials, candidate, package, state, folder):
    """Bind actual checks to the skill bytes, source materials and executor."""
    files = {p.relative_to(candidate).as_posix(): sha256(p.read_bytes()).hexdigest()
             for p in sorted(candidate.rglob("*")) if p.is_file()}
    import os
    binding = {"files": files, "environment": inventory, "budget": settings, "materials": materials,
               "source_check_version": 2}
    digest = sha256(json.dumps(binding, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    old = package.get("resource_check", {})
    base = Path(state).resolve().parent
    scope = Path(os.path.commonpath([base, Path(folder).resolve()]))
    def with_locations(result):
        return {**result, "checks": [dict(row, evidence_dir=str((base / row["path"]).resolve().parent))
                                    for row in result.get("checks", [])]}
    if old.get("binding") == digest and old.get("checks_passed") is True and old.get("checks"):
        try:
            verified = True
            for row in old["checks"]:
                check = (base / row["path"]).resolve()
                if (not check.is_relative_to(scope) or check.name != "check.json" or
                        not row.get("sha256") or _source_proof(check) != row["sha256"] or read(check) != row["receipt"]):
                    verified = False
                    break
            if verified:
                return with_locations(old)
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if inventory.get("available") is True:
        folder.mkdir(parents=True, exist_ok=True)
        attempt = Path(tempfile.mkdtemp(dir=folder, prefix="attempt-")).resolve()
        result = resource_checks(actor, settings, materials, candidate, package, attempt, relative_to=base)
    else:
        result = {"status": "pending", "checks_passed": None, "evidence": [], "checks": [],
                  "reason": "Native executor unavailable", "environment": inventory}
    result["binding"] = digest
    package["resource_check"] = result
    save(state, package)
    return with_locations(result)


def validate_all(data, work, settings, revision_limit):
    from pipeline.actor import make_actor, native_environment
    from pipeline.library import freeze_admissions, publish

    sessions = rows(data, "sessions.jsonl")
    pool = rows(data, "heldout.jsonl")
    if any(t.get("split") != "evolution" for t in pool):
        raise ValueError("Expected evolution tasks in the validation pool")
    for field in ("id", "component_id"):
        trial_ids = [t[field] for t in pool if t.get(field)]
        source_ids = {s[field] for s in sessions if s.get(field)}
        if len(set(trial_ids)) != len(trial_ids) or source_ids.intersection(trial_ids):
            raise ValueError(f"Overlapping construction/trial identifiers: {field}")
    registry = read(work / "workflows.json")
    if registry["source_sha256"] != sha256((data / "sessions.jsonl").read_bytes()).hexdigest():
        raise ValueError("The source sessions differ from those used for construction")
    jobs = Path(tempfile.mkdtemp(dir=work, prefix="validation-"))
    ask = Builder(jobs / "builder")
    actor = make_actor(ask)
    inventory = native_environment(settings)
    decisions = {}
    admissions = []
    for wf in registry["workflows"]:
        key = wf["id"]
        trial_dir = jobs / key
        trial_dir.mkdir()
        candidate, state = candidate_paths(work, key)
        insufficient = support_status(wf, sessions)
        if insufficient:
            decisions[key] = "insufficient_recurrence"
            save(trial_dir / "support.json", {"reason": insufficient})
            save(jobs / "decisions.json", decisions)
            continue
        if not state.is_file():
            raise ValueError("Run build with the current M2/M3 contracts before validating")
        package = read(state)
        insufficient = support_status(wf, sessions, package)
        if insufficient:
            decisions[key] = "insufficient_recurrence"
            save(trial_dir / "support.json", {"reason": insufficient})
            save(jobs / "decisions.json", decisions)
            continue
        tasks = []
        sources = list(source_materials(wf, sessions))
        rechecks = 0

        def revise(old, feedback, new):
            nonlocal package, rechecks
            rechecks += 1
            issues = {i["task_id"] for i in feedback.get("issues", [])}
            triggers = [t for t in tasks if t["id"] in issues]
            package = construct(wf, sessions, ask, new, previous=package, feedback=feedback,
                                available_tools_and_dependencies=inventory)
            package["construction_environment"] = inventory
            check_dir = trial_dir / f"repair-{rechecks}"
            return check_version(actor, settings, inventory, sources + triggers, new, package,
                                 check_dir / "package.json", check_dir / "checks")

        check = check_version(actor, settings, inventory, sources, candidate, package, state,
                              trial_dir / "source-checks")
        while not check["checks_passed"] and rechecks < revision_limit:
            if not any(r.get("issues") and r.get("evidence") and
                       (r.get("resource_valid") is False or r.get("delivery_passed") is False)
                       for r in (row["receipt"] for row in check["checks"])):
                break
            new = trial_dir / f"repaired-{rechecks+1}" / key
            check = revise(candidate, {"source_checks": check}, new)
            candidate = new
        if check["checks_passed"]:
            tasks = matches(ask, wf, pool)
            save(trial_dir / "selection.json", [t["id"] for t in tasks])
            if not tasks:
                decisions[key] = "no_matching_evolution_task"
                save(jobs / "decisions.json", decisions)
                continue
            review = validate(candidate, tasks, actor=actor, revise=revise, settings=settings,
                              out=trial_dir / "pairs", library=work / "library",
                              max_revisions=revision_limit-rechecks)
            if review["decision"] == "admit":
                decision_path = Path(review["run_dir"]) / "decision.json"
                publish(work / "library", Path(review["admitted_path"]), decision_path)
                admissions.append(decision_path)
            decisions[key] = review["decision"]
        else:
            decisions[key] = "source_check_incomplete_or_failed"
        save(jobs / "decisions.json", decisions)
    snapshot = (jobs / "library").resolve()
    freeze_admissions(admissions, snapshot)
    save(work / "latest-validation.json", {"library": snapshot.relative_to(work.resolve()).as_posix()})
    return {"decisions": decisions, "records": str(jobs), "library": str(snapshot)}


def require_native(settings):
    from pipeline.actor import native_environment
    from pipeline.doctor import diagnose

    inventory = native_environment(settings)
    if not inventory["available"]:
        checks = diagnose(settings, inventory)["diagnostics"]
        problems = ", ".join(f"{key}={value}" for key, value in checks.items() if value != "ready")
        raise RuntimeError(f"OpenClaw unavailable ({problems}). See openclaw/README.md.")
    return inventory


def run_downstream(args, settings):
    from pipeline.actor import make_actor
    from pipeline.library import recover, run, scan

    if args.examples and args.library is not None:
        raise ValueError("--examples selects the bundled demonstration library. Choose one library source.")
    if args.examples:
        location = ROOT / "examples" / "skills"
    elif args.library is not None:
        location = args.library
    elif (args.work / "latest-validation.json").is_file():
        location = (args.work / read(args.work / "latest-validation.json")["library"]).resolve()
        if not location.is_relative_to(args.work.resolve()) or not location.is_dir():
            raise ValueError("Latest validation references a missing or external library")
    else:
        location = args.work / "library"
        if args.command == "list-skills" or args.arm != "direct":
            recover(args.work, location)
    if args.command == "list-skills":
        return {"library": str(location.resolve()), "scope": "demonstration" if args.examples else "admitted",
                "skills": sorted(scan(location, demonstration=args.examples))}
    if args.task_json and args.task_id:
        raise ValueError("Select a published task ID or supply a new task JSON file.")
    if args.examples and (not args.task_json or args.arm == "direct"):
        raise ValueError("Use --examples with --task-json for a new deployment request and --arm skill or both.")
    if args.task_json:
        task = read(args.task_json)
        task.setdefault("split", "deployment")
        task["inputs"] = bind_inputs(task["inputs"], args.task_json.resolve().parent)
        if args.examples:
            reserved = rows(ROOT / "data", "test.jsonl")
            if args.data.resolve() != (ROOT / "data").resolve():
                reserved.extend(rows(args.data, "test.jsonl"))
            assert_new_task(task, reserved)
        tasks = [task]
    else:
        tasks = rows(args.data, "test.jsonl")
        if args.task_id:
            tasks = [t for t in tasks if t["id"] == args.task_id]
            if not tasks:
                raise ValueError(f"Task ID missing from test.jsonl: {args.task_id}")
    assisted_arm = "demonstration" if args.examples else "skill"
    arms = ("direct", assisted_arm) if args.arm == "both" else (
        assisted_arm if args.arm == "skill" else args.arm,)
    if assisted_arm in arms:
        if not location.is_dir():
            raise ValueError(f"Library directory does not exist: {location}. Select --library or run validate.")
        scan(location, demonstration=args.examples)
    environment = require_native(settings)
    args.work.mkdir(parents=True, exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix="downstream-", dir=args.work)).resolve()
    save(job / "environment.json", environment)
    judge = Builder(job / "judge")
    result = run(tasks, library=location, actor=make_actor(judge), settings=settings,
                 out=job / "execution", arms=arms)
    if args.score:
        from pipeline.score import score_run
        result["quality"] = score_run(Path(result["run_dir"]), args.data / "rubrics.jsonl",
                                      observations=args.observations)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["inspect", "doctor", "build", "validate", "list-skills", "run", "pipeline"])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--work", type=Path, default=ROOT / "runs")
    parser.add_argument("--image", help="Native OpenClaw executor Docker image")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--max-calls", type=int, default=96)
    parser.add_argument("--max-io-tokens", type=int, default=16_000_000)
    parser.add_argument("--revisions", type=int, default=2)
    parser.add_argument("--library", type=Path, help="Registered skill library (default: WORK/library)")
    parser.add_argument("--examples", action="store_true",
                        help="Use the bundled demonstration skill for a new task, or list it")
    parser.add_argument("--task-id", help="Execute one frozen task from data/test.jsonl")
    parser.add_argument("--task-json", type=Path, help="Execute a new request with id, prompt, inputs and deliverables")
    parser.add_argument("--arm", choices=["direct", "skill", "both"], default="both")
    parser.add_argument("--score", action="store_true",
                        help="Apply the frozen item-level rubrics to anonymized formal test outputs")
    parser.add_argument("--observations", type=Path,
                        help="Additional hash-bound independent inspections for --score")
    args = parser.parse_args()
    if args.examples and args.command not in ("list-skills", "run"):
        parser.error("--examples is for list-skills or run --task-json")
    if args.score and (args.command not in ("run", "pipeline") or args.examples or args.task_json):
        parser.error("--score uses the published rubrics and frozen test tasks with run or pipeline")
    if args.score and not (args.data / "rubrics.jsonl").is_file():
        parser.error("--score requires rubrics.jsonl in the selected data directory")
    if args.observations and not args.score:
        parser.error("--observations requires --score")
    from pipeline.actor import IMAGE
    settings = {"image": args.image or IMAGE, "timeout": args.timeout, "max_calls": args.max_calls,
                "max_io_tokens": args.max_io_tokens}
    if min(args.timeout, args.max_calls, args.max_io_tokens) < 1 or args.revisions < 0:
        parser.error("Execution limits must be positive and --revisions must be nonnegative")
    if args.command == "inspect":
        result = inspect_data(args.data)
    elif args.command == "doctor":
        from pipeline.actor import native_environment
        from pipeline.doctor import diagnose
        result = diagnose(settings, native_environment(settings))
    elif args.command in ("list-skills", "run"):
        result = run_downstream(args, settings)
    elif args.command == "pipeline":
        if args.library is not None:
            parser.error("pipeline uses skills admitted under --work. Use run --library for an existing library.")
        require_native(settings)
        result = {"dataset": inspect_data(args.data), "construction": build_all(args.data, args.work, settings)}
        result["validation"] = validate_all(args.data, args.work, settings, args.revisions)
        args.library = Path(result["validation"]["library"])
        result["downstream"] = run_downstream(args, settings)
    elif args.command == "build":
        result = build_all(args.data, args.work, settings)
    else:
        result = validate_all(args.data, args.work, settings, args.revisions)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
