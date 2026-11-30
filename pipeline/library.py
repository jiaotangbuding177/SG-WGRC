"""Publish admitted versions and compare direct and native skill-library execution."""

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
from tempfile import TemporaryDirectory, mkdtemp

from .model import save
from .validate import _files, failed_execution


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _registry(root):
    registry = _read(root / "registry.json")
    if registry.get("version") != 1 or not isinstance(registry.get("skills"), dict):
        raise ValueError("Invalid skill registry")
    return registry


def _package(root, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError(f"Invalid skill directory name: {name!r}")
    path = root / name
    if path.resolve() != path or not path.is_dir():
        raise ValueError(f"Expected a regular skill directory for {name}")
    if any(p.resolve() != p for p in path.rglob("*")):
        raise ValueError(f"Skill directory contains a link or junction: {name}")
    return path


def _decision_entry(package, decision_path):
    decision_path = Path(decision_path).resolve()
    decision = _read(decision_path)
    if (decision_path.name != "decision.json" or decision.get("decision") != "admit"
            or Path(decision["admitted_path"]).resolve() != package
            or type(decision.get("version")) is not int or decision["version"] < 0):
        raise ValueError("The final decision must admit this exact package")
    files = _read(decision_path.parent / f"v{decision['version']}" / "files.json")
    if _files(_package(package.parent, package.name)) != files or decision.get("candidate_files", files) != files:
        raise ValueError("Package differs from the reviewed version")
    name_match = re.search(r"(?m)^name:\s*([\w-]+)\s*$",
                           (package / "SKILL.md").read_text(encoding="utf-8-sig"))
    return {"kind": "validated", "native_name": name_match.group(1) if name_match else package.name,
            "source": {"decision": "admit", "decision_sha256": sha256(decision_path.read_bytes()).hexdigest(),
                       "version": decision["version"], "decision_file": str(decision_path)}, "files": files}


def _proof(root, name, entry):
    """Resolve the original evidence and verify it against this exact package."""
    source = entry["source"]
    if entry["kind"] == "validated":
        path = (root / source["decision_file"]).resolve()
        digest = source["decision_sha256"]
    else:
        if not source.get("record_file"):
            raise ValueError("Original retained catalog missing. Re-import this library from the frozen WRD release.")
        path = (root / source["record_file"]).resolve()
        digest = source.get("record_sha256")
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Admission evidence missing or changed for {name}")
    record = _read(path)
    if entry["kind"] == "historical":
        files = {p[len(name)+1:]: v for p, v in record["sha256"].items() if p.startswith(name + "/")}
        if not record.get("matches_original_manifest") or files != entry["files"]:
            raise ValueError(f"Historical catalog disagrees with {name}")
    else:
        if (record.get("decision") != "admit" or record.get("version") != source["version"]
                or PureWindowsPath(record["admitted_path"]).name != name):
            raise ValueError(f"Admission decision disagrees with {name}")
        manifest = record.get("candidate_files")
        if manifest is None:
            # Registries created before decisions embedded package hashes.
            manifest = _read(path.parent / f"v{source['version']}" / "files.json")
        if manifest != entry["files"]:
            raise ValueError(f"Admission file list disagrees with {name}")
    return path


def _copy_proof(original, target, name, entry):
    if entry["kind"] == "demonstration":
        return
    path = _proof(original, name, entry)
    source = entry["source"]
    historical = entry["kind"] == "historical"
    digest = source["record_sha256" if historical else "decision_sha256"]
    relative = Path(".admissions") / digest / ("catalog.json" if historical else "decision.json")
    dest = target / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    if path != dest and not dest.is_file():
        shutil.copyfile(path, dest)
    if sha256(dest.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Stored admission evidence changed for {name}")
    if not historical and "candidate_files" not in _read(path):
        save(dest.parent / f"v{source['version']}" / "files.json", entry["files"])
    source["record_file" if historical else "decision_file"] = relative.as_posix()


def _admission(entry, demonstration):
    source = entry.get("source", {})
    if demonstration:
        if (entry.get("kind") != "demonstration" or source.get("decision") != "candidate"
                or not source.get("recipe") or not source.get("record")):
            raise ValueError("A demonstration registry must identify the candidate and its construction")
    elif entry.get("kind") == "historical":
        if (source.get("decision") != "retained" or not source.get("record")
                or not str(source.get("url", "")).startswith("https://")):
            raise ValueError("Historical skills require a retained source record and URL")
    elif entry.get("kind") == "validated":
        if (source.get("decision") != "admit"
                or not re.fullmatch("[0-9a-f]{64}", str(source.get("decision_sha256", "")))):
            raise ValueError("Validated skills require an admission receipt fingerprint")
    else:
        raise ValueError("Unknown skill admission source")


def scan(library, *, demonstration=False):
    """Return active, hash-verified packages in the registry; ignore unregistered folders."""
    root = Path(library).resolve()
    return _scan(root, _registry(root), demonstration)


def _scan(root, registry, demonstration):
    skills = {}
    for name, entry in registry["skills"].items():
        _admission(entry, demonstration)
        if entry.get("active", True) is False:
            continue
        path = _package(root, name)
        if _files(path) != entry["files"]:
            raise ValueError(f"Skill differs from its admitted version: {name}")
        if not demonstration:
            _proof(root, name, entry)
        skills[name] = path
    return skills


@contextmanager
def _writer(root):
    """Serialize writes across local publishers; OS releases lock on process exit."""
    with (root / ".registry.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if handle.seek(0, 2) == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield


def publish(library, admitted_path, decision_path):
    """Bind a validated package to the exact bytes admitted by a persisted review."""
    root = Path(library).resolve()
    package = Path(admitted_path).resolve()
    if package.parent != root:
        raise ValueError("The admitted package must reside in this library")
    entry = _decision_entry(package, decision_path)
    with _writer(root):
        _copy_proof(root, root, package.name, entry)
        registry = _registry(root) if (root / "registry.json").exists() else {"version": 1, "skills": {}}
        for key, existing in registry["skills"].items():
            if key != package.name and existing.get("native_name", key) == entry["native_name"]:
                existing["active"] = False
        registry["skills"][package.name] = entry
        save(root / "registry.json", registry)
    return registry


def freeze_admissions(decision_paths, destination):
    """Create the formal library for exactly one validation run, including zero admissions."""
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        target = Path(temp) / "library"
        target.mkdir()
        entries, native_names = {}, set()
        for path in map(Path, decision_paths):
            package = Path(_read(path)["admitted_path"]).resolve()
            entry = _decision_entry(package, path)
            if entry["native_name"] in native_names or package.name in entries:
                raise ValueError("A validation run selected two versions of one skill")
            native_names.add(entry["native_name"])
            _copy_proof(package.parent, target, package.name, entry)
            shutil.copytree(package, target / package.name)
            entries[package.name] = entry
        save(target / "registry.json", {"version": 1, "skills": entries})
        scan(target)
        target.rename(destination)
    return destination


def recover(work, library):
    """Register prior admissions from this workspace without repeating trials."""
    root = Path(library).resolve()
    root.mkdir(parents=True, exist_ok=True)
    receipts = sorted(Path(work).glob("validation-*/**/decision.json"),
                      key=lambda path: (path.stat().st_mtime_ns, str(path)))
    for path in receipts:
        if ".admissions" in path.relative_to(work).parts:
            continue
        decision = _read(path)
        if decision.get("decision") == "admit":
            package = Path(decision["admitted_path"]).resolve()
            if package.parent == root:
                publish(root, package, path)
    with _writer(root):
        if not (root / "registry.json").exists():
            if any(p.is_dir() for p in root.iterdir()):
                raise ValueError("No admission receipts for the supplied skill directory")
            save(root / "registry.json", {"version": 1, "skills": {}})
    return scan(root)


def _output_name(item):
    name = item["filename"] if isinstance(item, dict) else item
    if (not isinstance(name, str) or not name or "\\" in name or ":" in name
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError(f"Invalid deliverable name: {name!r}")
    return PurePosixPath(name).as_posix()


def _inventory(folder, names):
    base = folder / "workspace" / "outputs"
    inventory = []
    for name in names:
        path = base / name
        row = {"filename": name, "present": False}
        if path.resolve().is_relative_to(folder.resolve()) and path.resolve() == path and path.is_file():
            with path.open("rb") as stream:
                digest = sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            row.update(present=True, bytes=path.stat().st_size, sha256=digest.hexdigest(),
                       artifact=path.relative_to(folder).as_posix())
        inventory.append(row)
    return inventory


def _summarize(results, arms, total_tasks):
    summary = {}
    for arm in arms:
        rows = [row for row in results if row["arm"] == arm]
        delivery = Counter("passed" if r["delivery_passed"] is True else
                           "failed" if r["delivery_passed"] is False else "unknown" for r in rows)
        def measured(row, key):
            # The native relay counts dispatched calls even when a provider
            # omits a token receipt. Each metric carries its own coverage.
            return (type(row.get(key)) is int and row[key] >= 0 and
                    (key == "calls" or row.get("usage_complete") is True))

        metrics = ("tokens", "calls")
        complete = [r for r in rows if all(measured(r, k) for k in metrics)]
        coverage = {k: sum(measured(r, k) for r in rows) for k in metrics}
        available = {k: sum(r[k] for r in rows if measured(r, k)) for k in metrics}
        finished = len(rows) == total_tasks
        summary[arm] = {"completed_receipts": len(rows), "total_tasks": total_tasks,
                        "delivery": {k: delivery[k] for k in ("passed", "failed", "unknown")},
                        "task_success_rate": delivery["passed"] / total_tasks
                        if finished and not delivery["unknown"] else None,
                        "complete_usage_tasks": len(complete),
                        "known_usage_on_complete_tasks": {k: sum(r[k] for r in complete) for k in metrics},
                        "measured_tasks": coverage, "known_usage": available,
                        **{k: available[k] if coverage[k] == total_tasks else None for k in metrics}}
    return summary


def run(tasks, *, library, actor, settings, out, arms=("direct", "skill")):
    """Run the same frozen test requests under a fixed actor in isolated workspaces.

    The native actor receives None or the entire hash-verified library. Its
    receipt supplies library_usage, including observed reads and resource use.
    A chosen subset of the original test tasks is supported.
    """
    tasks, arms = list(tasks), tuple(arms)
    if (not arms or len(set(arms)) != len(arms) or set(arms) - {"direct", "skill", "demonstration"}
            or {"skill", "demonstration"} <= set(arms)):
        raise ValueError("Select one library type (admitted or demonstration), optionally paired with direct")
    demo = "demonstration" in arms
    uses_library = demo or "skill" in arms
    ids = [task["id"] for task in tasks]
    if not ids or not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Supply one or more uniquely identified test tasks")
    required = []
    for task in tasks:
        if (task.get("split") not in ("test", "deployment", "new") or not task.get("prompt")
                or not isinstance(task.get("inputs"), dict)):
            raise ValueError(f"Expected a test or deployment request and bound inputs: {task['id']}")
        if demo and task["split"] not in ("deployment", "new"):
            raise ValueError("Demonstration candidates can only be used on new deployment requests")
        names = [_output_name(item) for item in task["deliverables"]]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"Repeated or missing deliverable slots in {task['id']}")
        required.append(names)
    output = Path(out).resolve()
    if uses_library:
        original = Path(library).resolve()
        if output.is_relative_to(original):
            raise ValueError("Place evaluation results outside the frozen skill library")
        registry = _registry(original)
        packages = _scan(original, registry, demo)
    output.mkdir(parents=True, exist_ok=True)
    experiment = Path(mkdtemp(dir=output, prefix="test-"))
    frozen = {}
    if uses_library:
        snapshot = experiment / "library"
        snapshot.mkdir()
        for name, path in packages.items():
            shutil.copytree(path, snapshot / name)
            _copy_proof(original, snapshot, name, registry["skills"][name])
        registry["skills"] = {name: registry["skills"][name] for name in packages}
        save(snapshot / "registry.json", registry)
        frozen = scan(snapshot, demonstration=demo)
    save(experiment / "protocol.json", {"arms": arms, "settings": settings, "tasks": tasks,
                                        "skill_ids": sorted(frozen)})
    results = []
    for index, task in enumerate(tasks):
        for arm in arms:
            folder = experiment / f"task-{index + 1:04d}" / arm
            folder.mkdir(parents=True)
            catalog = scan(snapshot, demonstration=demo) if arm != "direct" else None
            try:
                receipt = actor(deepcopy(task), catalog, deepcopy(settings), folder)
                if not isinstance(receipt, dict):
                    raise ValueError("Expected a JSON object from the task executor")
            except Exception as exc:
                receipt = failed_execution(folder, exc)
            artifacts = _inventory(folder, required[index])
            final = receipt.get("delivery_passed")
            if final is True and any(not r.get("bytes") for r in artifacts):
                final = False
            if arm != "direct":
                # Preserve the final run's evidence if the actor changed the frozen input.
                try:
                    if scan(snapshot, demonstration=demo) != frozen:
                        raise ValueError("Library membership changed")
                except (OSError, ValueError, KeyError) as exc:
                    save(folder / "invalid-execution.json", {"receipt": receipt, "error": str(exc)})
                    raise ValueError("Frozen library changed during downstream execution") from exc
            result = {**receipt, "task_id": task["id"], "arm": arm, "deliverables": artifacts,
                      "delivery_passed": final if type(final) is bool else None}
            save(folder / "receipt.json", result)
            results.append({"task_id": task["id"], "arm": arm, "receipt": (folder.relative_to(experiment)
                            / "receipt.json").as_posix(), **{k: result.get(k) for k in
                            ("delivery_passed", "usage_complete", "tokens", "calls", "library_usage")}})
            summary = {"run_dir": str(experiment), "arms": _summarize(results, arms, len(tasks)),
                       "results": results}
            save(experiment / "results.json", summary)
    return summary
