"""Paired evolution-set trials and admission of one candidate skill.

Adapted from the historical pipeline's workflow/stages.py::review_task. The
executor supplies observed delivery, reuse, resource checks and all-attempt
usage. This module applies the decision rather than asking a model to predict
savings. Construction and revision expenses are separate from business trials.
"""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile


def _save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _files(folder):
    """Fingerprint the exact skill version used in each trial."""
    if not (folder / "SKILL.md").is_file():
        raise ValueError(f"Missing SKILL.md in {folder}")
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Skill package contains a symlink: {path}")
        if path.is_file():
            files[path.relative_to(folder).as_posix()] = sha256(path.read_bytes()).hexdigest()
    return files


def _evidence(record):
    refs = record.get("evidence")
    return isinstance(refs, list) and any(isinstance(r, str) and r.strip() for r in refs)


def failed_execution(folder, error):
    """Keep native measurements when later observation or review raised."""
    receipt = {"delivery_passed": None, "reused": None, "resource_valid": None,
               "calls": None, "tokens": None, "usage_complete": False}
    path = Path(folder) / "execution.json"
    if path.is_file():
        try:
            measured = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(measured, dict):
                receipt.update(measured)
        except (OSError, ValueError):
            pass
    receipt["error"] = f"{type(error).__name__}: {error}"
    return receipt


def _trial(actor, task, skill, settings, folder):
    folder.mkdir(parents=True)
    try:
        record = actor(deepcopy(task), skill, deepcopy(settings), folder)
        if not isinstance(record, dict):
            raise ValueError("Actor must return a JSON receipt")
    except Exception as exc:
        record = failed_execution(folder, exc)
    record["evidence_dir"] = str(folder.resolve())
    _save(folder / "trial-receipt.json", record)
    return record


def _measured(record):
    return record.get("usage_complete") is True and all(
        type(record.get(key)) is int and record[key] >= 0 for key in ("tokens", "calls")
    ) and record["calls"] > 0


def _review(pairs):
    reasons, issues = [], []
    totals = {}
    pending = False
    confirmed_failure = False

    def add_issue(pair, message, **detail):
        receipt = pair["skill"]
        if _evidence(receipt):
            issues.append({"task_id": pair["task_id"], "issue": message,
                           "evidence": receipt["evidence"], **detail})

    for arm in ("direct", "skill"):
        receipts = [pair[arm] for pair in pairs]
        totals[arm] = {"tokens": sum(r["tokens"] for r in receipts) if all(_measured(r) for r in receipts) else None,
                       "calls": sum(r["calls"] for r in receipts) if all(
                           type(r.get("calls")) is int and r["calls"] >= 0 for r in receipts) else None}
        if totals[arm]["tokens"] is None:
            reasons.append(f"{arm}: incomplete all-attempt usage")
            pending = True
        for pair, receipt in zip(pairs, receipts):
            prefix = f"{pair['task_id']}/{arm}"
            if not _evidence(receipt):
                reasons.append(f"{prefix}: missing evidence")
                pending = True
            delivered = receipt.get("delivery_passed")
            if type(delivered) is not bool:
                reasons.append(f"{prefix}: delivery unverified")
                pending = True
            elif arm == "skill" and not delivered:
                reasons.append(f"{prefix}: required delivery failed")
                confirmed_failure = True
                add_issue(pair, "Required delivery failed on this matched task.")
            if arm == "skill":
                for issue in receipt.get("issues") or []:
                    if issue and _evidence(receipt):
                        issues.append({"task_id": pair["task_id"], "issue": issue,
                                       "evidence": receipt["evidence"]})
                if type(receipt.get("reused")) is not bool:
                    reasons.append(f"{prefix}: reuse unverified")
                    pending = True
                if receipt.get("resource_valid") is False:
                    reasons.append(f"{prefix}: resource failed")
                    confirmed_failure = True
                    add_issue(pair, "A required resource failed its observed check.")
                elif receipt.get("reused") is True and receipt.get("resource_valid") is not True:
                    reasons.append(f"{prefix}: resource behavior unverified")
                    pending = True
    if not any(p["skill"].get("reused") is True for p in pairs):
        reasons.append("No observed reuse across the paired tasks")
        if all(p["skill"].get("reused") is False for p in pairs):
            confirmed_failure = True
            for pair in pairs:
                add_issue(pair, "The matched task showed no skill reuse; inspect the task and its trace.")
    for metric in ("tokens", "calls"):
        if any(totals[a][metric] is None for a in totals) or totals["skill"][metric] < totals["direct"][metric]:
            continue
        reasons.append(f"Aggregate {metric} did not decrease")
        if not all(p[a].get("calls", 0) and p[a].get("calls", 0) > 0 for p in pairs for a in ("direct", "skill")):
            continue
        confirmed_failure = True
        for pair in pairs:
            direct, skill = pair["direct"], pair["skill"]
            if skill[metric] >= direct[metric] and _evidence(direct):
                add_issue(pair, f"Inspect the extra or unreduced {metric} in this pair.",
                          paired_cost={"metric": metric, "direct": direct[metric],
                            "skill": skill[metric], "total_direct": totals["direct"][metric],
                            "total_skill": totals["skill"][metric]},
                          evidence_dirs={k: pair[k].get("evidence_dir") for k in ("direct", "skill")})
    if confirmed_failure and issues:
        decision = "revise"
    elif pending:
        decision = "pending"
    elif not reasons:
        decision = "admit"
    elif issues:
        decision = "revise"
    else:
        decision = "reject"
    return {"decision": decision, "pending_evidence": pending, "reasons": reasons, "issues": issues, "totals": totals,
            "pairs": pairs}


def _affected(receipt, before, after):
    """Reuse an unaffected trial only with complete resource-use evidence."""
    if before.keys() != after.keys() or before["SKILL.md"] != after["SKILL.md"]:
        return True
    changed = {k for k in after if before[k] != after[k]}
    deps = receipt.get("used_paths")
    if receipt.get("dependencies_complete") is not True or not isinstance(deps, list):
        return True
    if any(not isinstance(path, str) or path not in before for path in deps):
        return True
    return bool(changed.intersection(deps))


def _admit(candidate, name, library, version):
    """Publish one complete version atomically; preserve previous versions."""
    library.mkdir(parents=True, exist_ok=True)
    destination = library / name
    if destination.exists() and _files(destination) != version:
        tag = sha256(json.dumps(version, sort_keys=True).encode()).hexdigest()[:16]
        destination = library / f"{name}-{tag}"
    if destination.exists() and _files(destination) == version:
        return destination
    with tempfile.TemporaryDirectory(dir=library) as tmp:
        staging = Path(tmp) / "skill"
        shutil.copytree(candidate, staging)
        try:
            staging.rename(destination)
        except OSError:
            if not destination.exists() or _files(destination) != version:
                raise
    return destination


def validate(candidate, tasks, *, actor, revise, settings, out, library, max_revisions=2):
    """Validate a candidate on a preselected list of matching evolution tasks.

    actor(task, skill_or_None, settings, trial_dir) returns JSON with
    delivery_passed, reused, resource_valid, evidence, issues, usage_complete,
    tokens and calls. All retries, retrieval, adaptation and error recovery
    count. The runner must isolate the two workspaces and collect evidence
    from actual traces, outputs, and resource checks. Unknowns use null.

    revise(old_skill, feedback, new_skill) writes a complete package to a
    fresh path and returns {checks_passed, evidence} for rechecks on triggering and original
    materials. Resource-only changes reuse prior outcomes only where a complete
    list of consulted candidate paths proves the task unaffected. Pass None to
    disable automatic revision.
    """
    candidate, out, library = map(lambda p: Path(p).resolve(), (candidate, out, library))
    if any(p == candidate or candidate in p.parents for p in (out, library)):
        raise ValueError("Output and library must be outside the candidate package")
    if type(max_revisions) is not int or max_revisions < 0 or not tasks:
        raise ValueError("Require at least one selected evolution task and a nonnegative revision limit")
    ids = [task.get("id") or task.get("task_id") for task in tasks]
    if any(task.get("split") != "evolution" for task in tasks):
        raise ValueError("Candidate validation accepts only evolution tasks")
    if any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Selected evolution tasks must have distinct string IDs")
    version = _files(candidate)
    out.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=f"{candidate.name}-", dir=out))
    _save(run / "protocol.json", {"settings": settings, "tasks": tasks})
    skill = run / "v0" / "candidate"
    shutil.copytree(candidate, skill)
    direct, previous = {}, {}
    previous_version = None
    triggered = set()
    for n in range(max_revisions + 1):
        stage = skill.parent
        _save(stage / "files.json", version)
        pairs = []
        for index, (task_id, task) in enumerate(zip(ids, tasks)):
            if task_id not in direct:
                direct[task_id] = _trial(actor, task, None, settings, run / "direct" / str(index))
            carried = (previous_version is not None and task_id not in triggered
                       and not _affected(previous[task_id], previous_version, version))
            if not carried:
                previous[task_id] = _trial(actor, task, skill, settings, stage / "trials" / str(index))
            pairs.append({"task_id": task_id, "task": task, "direct": direct[task_id],
                          "skill": previous[task_id], "unchanged_dependencies": carried})
        if _files(skill) != version:
            raise ValueError("Executor modified the mounted candidate; paired evidence is invalid")
        review = _review(pairs)
        review.update(version=n, run_dir=str(run), candidate_files=version)
        _save(stage / "review.json", review)
        if review["decision"] == "admit":
            review["admitted_path"] = str(_admit(skill, candidate.name, library, version))
        if review["decision"] != "revise":
            break
        if revise is None or n == max_revisions:
            review["decision"] = "pending" if review["pending_evidence"] else "reject"
            review["reasons"].append("No further candidate revision is available in this run.")
            break
        new_skill = run / f"v{n+1}" / "candidate"
        new_skill.parent.mkdir()
        try:
            check = revise(skill, deepcopy(review), new_skill)
        except Exception as exc:
            check = {"checks_passed": None, "error": f"{type(exc).__name__}: {exc}"}
        _save(new_skill.parent / "recheck.json", check)
        if not isinstance(check, dict) or check.get("checks_passed") is not True or not _evidence(check):
            failed = isinstance(check, dict) and check.get("checks_passed") is False and _evidence(check)
            review["decision"] = "reject" if failed else "pending"
            review["reasons"].append("Revision lacks a successful, evidenced resource recheck")
            break
        if _files(skill) != version:
            raise ValueError("Revision changed the original tested package")
        try:
            updated = _files(new_skill)
        except (OSError, ValueError) as exc:
            review["decision"] = "pending"
            review["reasons"].append(f"Revised package unavailable: {exc}")
            break
        if updated == version:
            review["decision"] = "reject"
            review["reasons"].append("Revision produced no package change")
            break
        triggered = {issue["task_id"] for issue in review["issues"]}
        skill, previous_version, version = new_skill, version, updated
    _save(run / "decision.json", review)
    return review
