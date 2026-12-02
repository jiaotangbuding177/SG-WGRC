"""Run evidence-based workflow grouping and post-trial execution diagnostics in native SG-WGRC."""
import argparse
import csv
from hashlib import sha256
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import inspect
from io import StringIO
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys

from group_workflows import group_recovered
from revision_plan import number, plan_review, regression_gate


HERE = Path(__file__).resolve().parent
METHODS = HERE.parent / "规模与执行诊断"
for folder in ("路线", "组织", "执行诊断"):
    sys.path.append(str(METHODS / folder))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def digest_json(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def checked_recovery(response, session):
    """Check the native recover contract before a response becomes a reusable checkpoint."""
    from pipeline.build import _array, _known_ids, _string
    turns = [t["id"] for t in session["turns"]]
    for item in _array(response, "instances"):
        _string(item, "goal")
        operations = _array(item, "operations")
        if not operations or not all(isinstance(op, str) and op.strip() for op in operations):
            raise ValueError("Expected ordered, nonempty work steps")
        _known_ids(_array(item, "turn_ids"), turns, "recovered turns")
    return response


def reader_items(pairs):
    """Require the native artifact reader's result for each requested deliverable."""
    rows = []
    for pair in pairs:
        checks = {}
        for arm in ("direct", "skill"):
            receipt = pair[arm]
            if "delivery-checks.json" in (receipt.get("evidence") or []) and receipt.get("evidence_dir"):
                path = Path(receipt["evidence_dir"]) / "delivery-checks.json"
                if path.is_file():
                    checks[arm] = read(path).get("files", {})
        for name in pair["task"]["deliverables"]:
            item = {"task_id": pair["task_id"], "item_id": "delivery:" + name, "floor": 1,
                    "requirement": "Native artifact reader accepts " + name, "evidence": []}
            for arm in ("direct", "skill"):
                record = checks.get(arm, {}).get(name, {})
                item[arm] = {"passed": 1, "failed": 0}.get(record.get("status"))
                if item[arm] is not None:
                    item["evidence"].append(f"{arm}/delivery-checks.json#{name}")
            rows.append(item)
    return rows


def csv_precondition_findings(pair, report, candidate):
    """Check a declared missing column against the staged input and the tested instructions."""
    if report["comparability"] is not True or pair["direct"].get("delivery_passed") is not True:
        return []
    declines = [row for row in report["findings"]
                if row["kind"] in ("declared_nonuse", "declared_resource_nonuse")]
    inputs = pair["task"].get("inputs", {})
    if len(inputs) != 1 or not declines:
        return []
    name, value = next(iter(inputs.items()))
    if not name.lower().endswith(".csv"):
        return []
    from pipeline import actor, materials
    raw = materials.material_bytes(value)
    try:
        header = next(csv.reader(StringIO(raw.decode("utf-8-sig")), strict=True), [])
    except (UnicodeError, csv.Error):
        return []
    if len(header) < 2 or any(not col.strip() for col in header) or len(header) != len(set(header)):
        return []
    names = {column.strip().casefold() for column in header}
    text = (candidate / "SKILL.md").read_text(encoding="utf-8-sig")
    # An existing conditional branch merits semantic review, not a second automatic edit.
    if re.search(r"\b(?:fallback|otherwise|unless|if)\b|回退|未提供时|缺少时|缺失时|否则|如果|若", text, re.I):
        return []
    split = re.split(r"(?m)^### (\d+)\. ", text)
    if len(split) < 3:
        return []
    steps = dict(zip(split[1::2], split[2::2]))
    root = Path(pair["skill"]["evidence_dir"])
    utterances = {}
    for session, rows in actor._sessions(root):
        for seq, event in rows:
            message = event.get("message", event)
            if message.get("role") == "assistant" and isinstance(message.get("content"), list):
                utterances[f"skill/{session}:{seq}"] = [
                    line for block in message["content"] if block.get("type") == "text"
                    for line in str(block.get("text", "")).splitlines()]
    from native_events import public_nonuse
    sid = next(iter(actor._packages(candidate)))
    resources = [p.relative_to(candidate).as_posix() for p in candidate.rglob("*") if p.is_file()]
    # An explicit quoted field is needed to test absence without interpreting free prose.
    missing = (r'(?:缺少(?:必需)?(?:字段|列)\s*|missing (?:required )?column\s+)'
               r'["“`‘\']([^"”`’\'\r\n]{1,80})["”`’\']')
    subject = r'(?:(?:the |current )?(?:input|CSV)(?: is)?\s+|(?:当前)?(?:输入|表格|文件|CSV))?'
    prefix = re.compile(r'^(?:因为|由于|because\s+)?'+subject+missing+r'\s*[,，;；]\s*', re.I)
    suffix = re.compile(r'\s*(?:因为|由于|\bbecause\s+)'+subject+missing+r'\s*[。.!！]?$', re.I)
    findings = []
    for row in declines:
        whole = row["kind"] == "declared_nonuse"
        if whole and pair["skill"].get("reused") is not False:
            continue
        refs = row["evidence"]
        read_ref = next((ref for ref in refs if re.search(r":\d+\+\d+$", ref)), None)
        if not read_ref:
            continue
        for line in utterances.get(refs[-1], []):
            statement = public_nonuse(line, sid, read_ref, resources)
            # Link the reason and target in the same public declaration.
            reason = prefix.search(line.strip()) or suffix.search(line.strip())
            if not reason or not statement:
                continue
            field = reason.group(1)
            term = re.escape(field)
            if field.isascii():
                term = r"(?<![A-Za-z0-9_])" + term + r"(?![A-Za-z0-9_])"
            if field.strip().casefold() in names or re.search(term, split[0], re.I):
                continue
            path = statement.get("path")
            if (whole and path) or (not whole and path != row["component"]["path"]):
                continue
            required = re.compile(r'(?:必需字段|必需列|required column)\s*["“`‘\']'
                                  + re.escape(field) + r'["”`’\']', re.I)
            matched = [n for n, body in steps.items()
                       if (not path or f"]({path})" in body) and any(
                           required.search(entry.strip().split(". Output:", 1)[0])
                           for entry in body.splitlines() if entry.lstrip().startswith("Input:"))]
            if len(matched) != 1 or (whole and matched[0] != "1"):
                continue
            step = "s" + matched[0]
            input_name = name if name.startswith("inputs/") else "inputs/" + name
            findings.append({"kind":"verified_input_precondition", "component":"SKILL.md",
                             "confidence":"observed", "evidence":[*refs,"candidate/SKILL.md#"+step,
                                                                   "skill/workspace/"+input_name],
                             "input_sha256":sha256(raw).hexdigest(), "missing_column":field, "step":step,
                             "linked_model_calls":row.get("linked_model_calls", []),
                             "revision":("Describe the required source column in the trigger conditions." if whole
                                         else "State the input check and an applicable fallback at this step."),
                             "rerun":"Recheck this input plus a working input with the column; repeat the original pairs.",
                             "edit_scope":{"metadata_fields":["when_to_use"] if whole else [],
                                           "step_ids":[] if whole else [step], "paths":[]}})
    return findings


def scored_items(audit_dir, workflow, review):
    """Accept externally scored items only for this rubric and the exact two executions."""
    audit_path = audit_dir / workflow / f"v{review['version']}.json"
    if not audit_path.is_file():
        raise ValueError("Missing paired item audit: " + str(audit_path))
    audit = read(audit_path)
    rubric_path = audit_dir / "rubric.json"
    rubric_sha = file_hash(rubric_path)
    if audit.get("rubric_sha256") != rubric_sha:
        raise ValueError("Item audit does not match the supplied frozen rubric")
    frozen = read(rubric_path)["frozen_tasks"]
    receipts, artifacts, expected = {}, {}, {}
    for pair in review["pairs"]:
        task = pair["task_id"]
        spec = frozen[task]
        if spec.get("prompt_sha256") != sha256(pair["task"]["prompt"].encode()).hexdigest():
            raise ValueError("Frozen rubric does not match the exact paired request: " + task)
        for criterion in spec["criteria"]:
            k = task, criterion["id"]
            if k in expected or not number(criterion["weight"]) or criterion["weight"] <= 0:
                raise ValueError("Invalid or duplicate frozen item: " + str(k))
            floor = criterion.get("floor")
            if floor is not None and (not number(floor) or not 0 <= floor <= criterion["weight"]):
                raise ValueError("Frozen score floor is outside the criterion's scale")
            expected[k] = criterion
        if not spec["criteria"]:
            raise ValueError("Paired task has no frozen criteria: " + task)
        receipts[task], artifacts[task] = {}, {}
        for arm in ("direct", "skill"):
            base = Path(pair[arm]["evidence_dir"])
            receipts[task][arm] = file_hash(base / "trial-receipt.json")
            output_root = (base / "workspace" / "outputs").resolve()
            slots = {}
            for name in pair["task"]["deliverables"]:
                path = (output_root / name).resolve()
                if not path.is_relative_to(output_root):
                    raise ValueError("Deliverable path escaped native output directory")
                slots[name] = file_hash(path) if path.is_file() else None
            artifacts[task][arm] = slots
    if (audit.get("receipt_sha256") != receipts or audit.get("candidate_files") != review["candidate_files"]
            or audit.get("artifact_sha256") != artifacts):
        raise ValueError("Audit does not match paired receipts, output files, or tested package")
    if not isinstance(audit.get("items"), list) or not audit["items"]:
        raise ValueError("Expected at least one independently scored rubric item")
    rows = audit["items"]
    if len(rows) != len(expected) or {(r["task_id"], r["item_id"]) for r in rows} != expected.keys():
        raise ValueError("Missing, duplicated or extra task-level rubric items")
    for r in rows:
        c = expected[r["task_id"], r["item_id"]]
        if (r.get("requirement") != c["full"] or r.get("weight") != c["weight"] or
                r.get("floor") != c.get("floor") or
                any(v is not None and (not number(v) or not 0 <= v <= c["weight"])
                    for v in (r.get("direct"), r.get("skill")))):
            raise ValueError("Item condition, weight, floor or score contradicts frozen rubric")
        pair = next(p for p in review["pairs"] if p["task_id"] == r["task_id"])
        observed_refs = list(r.get("evidence") or [])
        for arm in ("skill", "direct"):
            if r.get(arm) is not None and not any(isinstance(ref, str) and ref.startswith(arm + "/")
                                                  for ref in observed_refs):
                raise ValueError("Missing score evidence from the " + arm + " arm")
        for point in r.get("chain", []):
            if point.get("status") in ("pass", "fail"):
                refs = point.get("evidence") or []
                if not any(isinstance(ref, str) and ref.startswith("skill/") for ref in refs):
                    raise ValueError("Missing skill-arm observation at a scored checkpoint")
                observed_refs.extend(refs)
        for ref in observed_refs:
            location = PurePosixPath(ref.split("#", 1)[0])
            if (len(location.parts) < 2 or location.parts[0] not in ("skill", "direct")
                    or ".." in location.parts or "\\" in ref):
                raise ValueError("Expected arm/relative-evidence-path in item audit")
            arm = location.parts[0]
            root = Path(pair[arm]["evidence_dir"]).resolve()
            cited = root.joinpath(*location.parts[1:]).resolve()
            if (not cited.is_relative_to(root) or
                    file_hash(cited) != audit.get("evidence_sha256", {}).get(r["task_id"], {}).get(str(location))):
                raise ValueError("Cited item or step evidence does not match its frozen bytes")
    return rubric_sha, rows


class NativeMethods:
    def __init__(self, annotations=None, audit_dir=None, *, group_mode="auto", neighbors=None,
                 max_semantic_pairs=160, native_repo=None):
        self.annotations = read(annotations) if annotations else {}
        if group_mode == "auto":
            group_mode = "sparse" if self.annotations else "semantic"
        if group_mode not in {"exact", "sparse", "semantic"}:
            raise ValueError("Unknown grouping mode")
        if self.annotations and group_mode == "semantic":
            raise ValueError("Independent codings are accepted in exact and sparse modes")
        self.annotation_hash = file_hash(annotations) if annotations else None
        self.audit_dir = audit_dir
        self.native_repo = native_repo
        self.group_mode = group_mode
        self.neighbors = neighbors if neighbors is not None else (8 if group_mode == "semantic" else 16)
        self.max_semantic_pairs = max_semantic_pairs
        if self.neighbors < 1 or self.max_semantic_pairs < 1:
            raise ValueError("Grouping budgets must be positive")

    @property
    def group_profile(self):
        profile = {name: file_hash(HERE / name) for name in
                   ("method_pipeline.py", "group_workflows.py", "workflow_merge.py")}
        profile.update(annotations=self.annotation_hash, mode=self.group_mode)
        if self.group_mode != "exact":
            profile["neighbors"] = self.neighbors
            profile["sparse_group.py"] = file_hash(METHODS / "路线" / "sparse_group.py")
            try:
                profile["numpy"] = version("numpy")
            except PackageNotFoundError:
                profile["numpy"] = None
        if self.group_mode == "semantic":
            profile["max_pairs"] = self.max_semantic_pairs
            profile["semantic_group.py"] = file_hash(METHODS / "组织" / "semantic_group.py")
        return profile

    def group_builder(self, ask, sessions, work):
        from pipeline.model import save
        model = getattr(ask, "model", None)
        identity = (digest_json([model, getattr(ask, "url", None), os.getenv("SGWGRC_JSON_MODE", "1")])
                    if model else None)

        def grouped(stage, instructions, payload):
            if stage == "recover" and identity:
                key = digest_json([identity, instructions, payload])
                path = work / "recover-cache" / f"{key}.json"
                if path.exists():
                    row = read(path)
                    if row.get("request") != key or row.get("response_sha256") != digest_json(row.get("response")):
                        raise ValueError(f"Recovery checkpoint does not match its digest: {path}")
                    return checked_recovery(row["response"], payload["session"])
                response = checked_recovery(ask(stage, instructions, payload), payload["session"])
                save(path, {"request": key, "response": response, "response_sha256": digest_json(response)})
                return response
            if stage != "group":
                return ask(stage, instructions, payload)
            if self.group_mode == "semantic":
                module = import_module("semantic_group")
                result = module.group_recovered(payload, sessions, ask, k=self.neighbors,
                                                max_pairs=self.max_semantic_pairs,
                                                cache_dir=work / "route-pair-cache" if identity else None,
                                                cache_identity=identity)
            elif self.group_mode == "sparse":
                module = import_module("sparse_group")
                result = module.group_recovered(payload, sessions, self.annotations, k=self.neighbors)
            else:
                result = group_recovered(payload, sessions, self.annotations)
            save(work / "method-grouping.json", result)
            if self.group_mode == "semantic" and result.get("invalid_pairs", 0):
                raise RuntimeError(f'{result["invalid_pairs"]} invalid pair responses remain unreviewed. '
                                   'Inspect method-grouping.json and retry with the same --work directory. '
                                   'Malformed or unsupported answers cannot complete the grouping stage.')
            if self.group_mode == "semantic" and result["not_reviewed_due_to_budget"] > 0:
                raise RuntimeError(f'{result["not_reviewed_due_to_budget"]} retrieved pairs remain unreviewed. '
                                   'Rerun build with the same --work directory and model to resume, or increase '
                                   '--max-semantic-pairs. The partial audit is in method-grouping.json.')
            return {"groups": result["groups"]}
        return grouped

    @staticmethod
    def check_change(previous, revised, before_dir, after_dir, plan):
        """Enforce the diagnosed edit scope on the generated package before any admission."""
        actions = [action for row in plan["items"] if row["state"] == "localized_boundary"
                   for action in row["actions"] if action["operation"] == "propose_scoped_change"]
        allowed_steps = {a["step"] for a in actions}
        input_only_steps = set()
        allowed_files = {path for a in actions for path in a["targets"] if not path.startswith("SKILL.md#")}
        allowed_metadata = set()
        for issue in plan.get("execution_edits", []):
            scope = issue["edit_scope"]
            if issue["kind"] == "verified_input_precondition":
                input_only_steps.update(s for s in scope["step_ids"] if s not in allowed_steps)
            allowed_steps.update(scope["step_ids"])
            allowed_files.update(scope["paths"])
            allowed_metadata.update(scope["metadata_fields"])
        if not (allowed_steps or allowed_files or allowed_metadata):
            raise ValueError("No evidenced step, resource or metadata change")
        old_meta, new_meta = previous["metadata"], revised["metadata"]
        if any(old_meta.get(k) != new_meta.get(k) for k in (old_meta.keys() | new_meta.keys()) - allowed_metadata):
            raise ValueError("Revision changed metadata outside the diagnosed scope")
        before, after = previous["steps"], revised["steps"]
        if ([s["id"] for s in before] != [s["id"] for s in after] or
                any(a != b for a, b in zip(before, after) if a["id"] not in allowed_steps)):
            raise ValueError("Revision changed a step outside the diagnosed scope")
        for old_step,new_step in zip(before,after):
            if old_step["id"] in input_only_steps and any(old_step.get(k) != new_step.get(k)
                    for k in (old_step.keys() | new_step.keys()) - {"input"}):
                raise ValueError("A missing-column finding permits only the input instructions at this step")
        def resources(folder):
            return {p.relative_to(folder).as_posix(): file_hash(p) for p in folder.rglob("*")
                    if p.is_file() and p != folder / "SKILL.md"}
        old, new = resources(before_dir), resources(after_dir)
        if any(old.get(p) != new.get(p) for p in (old.keys() | new.keys()) - allowed_files):
            raise ValueError("Revision changed an unbound resource outside the diagnosed scope")

    def review_hook(self, workflow, get_package):
        history = []
        frozen_rubric = None
        missing_audits = []

        def examine(review):
            nonlocal frozen_rubric
            package = get_package()
            run = review.get("run_dir")
            candidate = Path(run) / f"v{review['version']}" / "candidate" if run else None
            reports = []
            if candidate and candidate.is_dir():
                from diagnose_pair import diagnose_native_pair
                for pair in review["pairs"]:
                    try:
                        report = diagnose_native_pair(pair, candidate, self.native_repo)
                        report["findings"].extend(csv_precondition_findings(pair, report, candidate))
                    except (KeyError, ValueError, OSError, TypeError) as error:
                        report = {"task_id": pair["task_id"], "comparability": None, "findings": [],
                                  "gaps": [f"Cannot interpret native execution evidence: {error}"]}
                    reports.append(report)
            review["execution_diagnostics"] = reports
            items = reader_items(review["pairs"])
            if self.audit_dir is not None:
                try:
                    rubric, scored = scored_items(self.audit_dir, workflow, review)
                    if frozen_rubric is not None and rubric != frozen_rubric:
                        raise ValueError("The rubric changed between paired trials")
                    frozen_rubric = rubric
                    items.extend(scored)
                    for report in reports:
                        report["verified_quality_items"] = [
                            {k: row.get(k) for k in ("item_id", "requirement", "floor", "direct", "skill", "evidence")}
                            for row in scored if row["task_id"] == report["task_id"]]
                except (OSError, ValueError, KeyError, TypeError) as error:
                    review["decision"] = "pending"
                    review["reasons"].append(str(error))
                    missing_audits.append(review["version"])
                    return
            plan = plan_review(package, review, items)
            edits = execution_edits(review, package, reports)
            plan["execution_edits"] = edits
            review["revision_plan"] = plan
            if missing_audits:
                review["decision"] = "pending"
                review["reasons"].append("Replay with comparable audits for prior versions: " + str(missing_audits))
                return
            if history:
                # Protect the original targets AND previously repaired items.
                gates = [regression_gate(history[0], items)]
                if len(history) > 1:
                    gates.append(regression_gate(history[-1], items))
                review["item_regression"] = gates
            else:
                gates = []
            history.append(items)
            deficits = [r for r in plan["items"] if r["state"] not in ("no_deficit", "score_only")]
            located = [r for r in deficits if r["state"] == "localized_boundary"]
            if review["decision"] not in ("admit", "revise"):
                return
            if any(gate["status"] == "pending" for gate in gates):
                review["decision"] = "pending"
                review["reasons"].append("Paired regression evidence is incomplete or changed.")
            elif located or edits:
                review["decision"] = "revise"
                review["issues"].extend({"task_id": r["task_id"], "issue": r["requirement"],
                                         "evidence": r["evidence"]} for r in located)
                review["issues"].extend({"task_id": r["task_id"], "issue": r["revision"],
                                         "evidence": r["evidence"]} for r in edits)
            elif deficits or review["decision"] == "revise" or any(
                    g["status"] not in ("pass", "not_applicable") for g in gates):
                review["decision"] = "pending"
                review["reasons"].append("Review execution_diagnostics and item checkpoints for missing "
                                         "evidence before selecting a skill edit.")
        return examine


def execution_edits(review, package, reports):
    """Hand M3 only the files or instructions implicated by a failed paired check."""
    if review["decision"] != "revise":
        return []
    pairs = {pair["task_id"]: pair for pair in review["pairs"]}
    resources = {u["path"] for step in package["steps"] for u in step.get("uses", [])}
    steps = {step["id"] for step in package["steps"]}
    cost_issues = {issue["task_id"] for issue in review.get("issues", []) if issue.get("paired_cost")}
    edits = []
    for report in reports:
        task_id = report["task_id"]
        if report["comparability"] is not True:
            continue
        skill = pairs[task_id]["skill"]
        for row in report["findings"]:
            scope = row.get("edit_scope")
            if not scope or row["confidence"] != "observed" or not row["evidence"]:
                continue
            if row["kind"] == "verified_input_precondition":
                if "SKILL.md" not in review["candidate_files"] or row["step"] not in steps:
                    continue
                if not (task_id in cost_issues or any(skill.get(k) is False
                        for k in ("reused","resource_valid","delivery_passed"))):
                    continue
                if scope not in ({"paths":[], "step_ids":[], "metadata_fields":["when_to_use"]},
                                 {"paths":[], "step_ids":[row["step"]], "metadata_fields":[]}):
                    continue
            elif row["kind"] == "resource_repaired_and_retried":
                if task_id not in cost_issues and skill.get("resource_valid") is not False:
                    continue
                path = row["component"]["path"]
                if (path not in resources or path not in review["candidate_files"]
                        or scope != {"paths": [path], "step_ids": [], "metadata_fields": []}):
                    continue
            else:
                continue
            edits.append({"task_id": task_id, **row})
    return edits


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--pipeline-root", type=Path, required=True, help="Native SG-WGRC source directory")
    parser.add_argument("--annotations", type=Path, help="Independent step codings keyed by recovered instance ID")
    parser.add_argument("--group-mode", choices=["auto", "exact", "sparse", "semantic"], default="auto",
                        help="auto uses sparse grouping with codings and a bounded semantic review otherwise")
    parser.add_argument("--neighbors", type=int, help="Per-instance retrieval budget (semantic 8, sparse 16)")
    parser.add_argument("--max-semantic-pairs", type=int, default=160, help="Maximum pairs sent for semantic review")
    parser.add_argument("--audit-dir", type=Path, help="Frozen rubric.json and workflow-key/vN.json item audits")
    parser.add_argument("native_args", nargs=argparse.REMAINDER, help="Native build, validate or pipeline arguments")
    options = parser.parse_args()
    if not options.native_args or options.native_args[0] not in {"build", "validate", "pipeline"}:
        parser.error("Place build, validate or pipeline followed by its native options at the end")
    root = options.pipeline_root.resolve()
    if not (root / "sgwgrc.py").is_file():
        parser.error("The pipeline root must contain sgwgrc.py")
    sys.path.insert(0, str(root))
    import sgwgrc
    if "methods" not in inspect.signature(sgwgrc.main).parameters:
        parser.error("Apply native-method-hooks.patch to this SG-WGRC checkout first")
    sys.argv[1:] = options.native_args
    sgwgrc.main(methods=NativeMethods(options.annotations, options.audit_dir, group_mode=options.group_mode,
                                     neighbors=options.neighbors, max_semantic_pairs=options.max_semantic_pairs,
                                     native_repo=root))


if __name__ == "__main__":
    main()
