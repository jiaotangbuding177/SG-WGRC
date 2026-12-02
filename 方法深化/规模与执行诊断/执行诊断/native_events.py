"""Read OpenClaw transcripts locally. Output identifiers and hashes, not raw business content."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import posixpath
import re
import shlex
import sys
from tempfile import TemporaryDirectory


def load(path):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8-sig"))
    return {}


def digest(value):
    return sha256(value.encode()).hexdigest()


def model_calls(root):
    """Join a native tool-call ID to exactly one successful provider response."""
    ids = defaultdict(set)
    for receipt_path in (root / "model_http").glob("*/receipt.json"):
        folder = receipt_path.parent
        receipt = load(receipt_path)
        if receipt.get("status") != "COMPLETE" or receipt.get("http_status") != 200:
            continue
        view = load(folder / "response.inspection.json") or load(folder / "response.raw.json")
        for choice in view.get("choices", []):
            for tool in choice.get("message", {}).get("tool_calls", []) or []:
                if tool.get("id"):
                    ids[tool["id"]].add(folder.name)
    return {k: next(iter(v)) for k, v in ids.items() if len(v) == 1}


def package_paths(package):
    return {p.relative_to(package).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in sorted(package.rglob("*")) if p.is_file()}


def bindings(package, paths):
    result = defaultdict(list)
    heading = None
    for number, line in enumerate((package / "SKILL.md").read_text(encoding="utf-8-sig").splitlines(), 1):
        if line.startswith("#"):
            heading = number
        for path in paths:
            if path.startswith("resources/") and re.search(re.escape(path) + r"(?![\w./-])", line):
                result[path].append({"line": number, "heading_line": heading})
    return dict(result)


def argv(args):
    cmd = args.get("command", "")
    if not isinstance(cmd, str) or any(i in cmd for i in "\n\r;&|`$<>#\\"):
        return []
    try:
        return shlex.split(cmd)
    except ValueError:
        return []


def result_status(tool, message):
    details = message.get("details") or {}
    status = details.get("status") if isinstance(details, dict) else None
    code = details.get("exitCode", details.get("exit_code")) if isinstance(details, dict) else None
    if (message.get("isError") or status in ("error", "failed", "timeout", "timed_out")
            or type(code) is int and code != 0):
        return "failed"
    if status == "running":
        return "unknown"
    if tool == "exec" and code != 0:
        return "unknown"
    return "ok" if "isError" in message or code == 0 or status == "completed" else "unknown"


def canon(path, workdir):
    return posixpath.normpath(posixpath.join("/workspace", workdir, path)) if isinstance(path, str) else ""


def public_nonuse(line, sid, read_ref, paths):
    """A public declaration names the target or refers to the last verified full read."""
    line = line.strip()
    # Quoted examples, hypothetical branches and questions lack an observed decision.
    if not line or line.endswith(("?", "？")) or re.search(r"^(?:if\b|when\b|如果|若|假如|假设|例如|比如)", line, re.I):
        return None
    chunks = re.split(r"[。！!，,；;]\s*", line)
    prefix = (r"^(?:I (?:will not|won't|decline to) (?:use|follow|run)\s+(?:the\s+)?|"
              r"(?:我(?:决定|将|会)?\s*)?(?:不使用|不采用|不用|不执行|不运行|不走|不按)\s*)")
    boundary = r"(?=$|[ \t.。！!，,；;：:]|因为|改为|而是|执行|操作|处理)"
    for chunk in chunks:
        m = re.match(prefix, chunk.strip(), re.I)
        if not m:
            continue
        target = chunk.strip()[m.end():].strip("` ")
        direct = re.match(re.escape(sid)+r"(?:\s*(?:skill|workflow|技能|路线))?"+boundary, target, re.I)
        generic = re.match(r"(?:this (?:skill|workflow)|(?:这个|该|这条)(?:技能(?:的)?路线|技能|工作流|路线))"+boundary,
                           target, re.I)
        if direct or (generic and read_ref):
            return {"kind":"decline", "read_ref":read_ref}
        for path in paths:
            if not path.startswith("resources/scripts/"):
                continue
            label = posixpath.basename(path)
            unique = sum(posixpath.basename(p) == label for p in paths) == 1
            names = [f"/workspace/skills/{sid}/{path}"]
            if read_ref:
                names += [path] + ([label] if unique else [])
            for name in names:
                if re.match(re.escape(name)+r"(?:`|\s*脚本)?"+boundary, target, re.I):
                    return {"kind":"decline", "path":path, "read_ref":read_ref}
    return None


def session_events(actor, root, arm, sid, paths, body):
    by_call = model_calls(root)
    mounts = {f"/workspace/{mount}/{sid}/{p}": p for p in paths for mount in
              ("skills", "learned_skills", ".claude/skills")}
    emitted = []
    consumer = actor._module(actor.runtime_path()/"consumer.py") if arm == "skill" else None
    for session, rows in actor._sessions(root):
        pending, aliases, copies, ancestors = {}, {}, {}, {}
        last_write = {}
        last_read = None
        reads = {}
        if consumer:
            docs = {sid:{"content":body,"path":f"/workspace/skills/{sid}/SKILL.md"}}
            rows_read = consumer.skill_read_evidence([event for _,event in rows], docs)["reads"]
            reads = {r["tool_call_id"]:r for r in rows_read if r["complete_body_observed"]}
        for number, raw in rows:
            msg = raw.get("message", raw)
            blocks = msg.get("content")
            if not isinstance(blocks, list):
                continue
            ref = f"{arm}/{session}:{number}"
            if msg.get("role") == "assistant":
                for b in blocks:
                    if b.get("type") == "text" and sid and arm == "skill":
                        for line in str(b.get("text", "")).splitlines():
                            decision = public_nonuse(line, sid, last_read, paths)
                            if decision:
                                emitted.append(dict(decision, ref=ref, session=session))
                    if b.get("type") not in ("toolCall", "tool_use") or not b.get("id"):
                        continue
                    args = b.get("arguments", b.get("input"))
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            continue
                    if isinstance(args, dict):
                        pending[b["id"]] = (ref, b.get("name"), args)
                continue
            if msg.get("role") != "toolResult":
                continue
            key = msg.get("toolCallId", msg.get("tool_use_id"))
            if key not in pending:
                continue
            call_ref, tool, args = pending.pop(key)
            if tool == "read":
                requested = args.get("path") or args.get("file_path") or ""
                if re.search(r"(?:^|/)(?:skills|learned_skills)/[^/]+/SKILL\.md$", str(requested)):
                    last_read = None
                if key in reads:
                    last_read = call_ref+"+"+str(number)
                    emitted.append(dict(kind="read_skill", ref=last_read, session=session))
            workdir = args.get("workdir") or "/workspace"
            words = argv(args) if tool == "exec" else []
            status = result_status(tool, msg)
            event = dict(session=session, ref=call_ref+"+"+str(number), tool=tool, status=status,
                         model_call=(arm+"/"+by_call[key]) if key in by_call else None)
            text = "\n".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")
            error = None
            if status == "failed":
                # Chained tracebacks can contain a different first exception.
                text = text.rsplit("Traceback (most recent call last):", 1)[-1]
                errors = list(re.finditer(r"(?:^|\n)\s*([\w.]+(?:Error|Exception)):\s*([^\n]*)", text))
                error = errors[-1] if errors else None
                if error:
                    event["error_signature"] = digest(json.dumps([tool, words or args, error.group(0).strip()],
                                                                 sort_keys=True, ensure_ascii=False))
            path_map = mounts | aliases
            direct_path = canon(args.get("path", args.get("file_path")), workdir)
            if status == "ok":
                if tool in ("write","edit") and direct_path:
                    last_write[direct_path] = event["ref"]
                elif tool == "exec" and len(words) == 3 and words[0] == "cp":
                    last_write[canon(words[2], workdir)] = event["ref"]
            if tool in ("write", "edit") and direct_path in path_map:
                if direct_path in copies:
                    event["lineage_ref"] = copies[direct_path]
                emitted.append(dict(event, kind="edit", path=path_map[direct_path],
                                    working_file=digest(direct_path)))
            elif tool == "exec" and len(words) == 3 and words[0] == "cp":
                source, target = (canon(w, workdir) for w in words[1:])
                if status == "ok" and source != target and target.startswith("/workspace/") and target not in mounts:
                    # A later copy from an unrelated file invalidates old provenance.
                    aliases.pop(target, None)
                    copies.pop(target, None)
                    ancestors.pop(target, None)
                    # Ambiguous directory destinations cannot identify a copied file.
                    if (source in path_map and posixpath.basename(target)
                            and posixpath.splitext(target)[1] == posixpath.splitext(source)[1]):
                        aliases[target] = path_map[source]
                        copies[target] = event["ref"]
                        ancestors[target] = [*ancestors.get(source, []), digest(source)]
            else:
                matched = []
                if arm == "skill":
                    if (len(words) >= 2 and re.fullmatch(r"python(?:[23](?:\.\d+)?)?", posixpath.basename(words[0]))
                            and canon(words[1], workdir) in aliases):
                        matched = [(aliases[canon(words[1], workdir)], 1)]
                    else:
                        for path in paths:
                            if path.startswith("resources/") and actor._resource_operation(path, tool, args, sid):
                                idx = next((j for j,w in enumerate(words) if mounts.get(canon(w, workdir)) == path), None)
                                matched.append((path, idx))
                for path, idx in matched:
                    detail = dict(event, kind="run" if path.startswith("resources/scripts/") else "read_resource", path=path)
                    if idx is not None:
                        normalized = words[:]
                        normalized[idx] = path
                        # Equal argument text may point to an input rewritten between runs.
                        mentioned = [canon(arg.split("=",1)[-1], workdir) for i,arg in enumerate(words) if i != idx]
                        writes = [(p,last_write[p]) for p in mentioned if p in last_write]
                        detail["invocation_sig"] = digest(json.dumps([workdir, normalized, writes], ensure_ascii=False))
                        target = canon(words[idx], workdir)
                        detail["working_file"] = digest(target)
                        detail["copy_ancestors"] = ancestors.get(target, [])
                        if target in copies:
                            detail["lineage_ref"] = copies[target]
                        frames = re.findall(r'File "([^"]+)", line \d+', text)
                        detail["internal_traceback"] = bool(frames and canon(frames[-1], workdir) == target and
                                                            status == "failed" and error)
                        if detail["internal_traceback"]:
                            detail["exception_type"] = error.group(1)
                    emitted.append(detail)
                if not matched and status == "failed":
                    emitted.append(dict(event, kind="tool_error"))
    return emitted


def trace_arm(actor, root, arm, sid, paths, body, receipt):
    events = session_events(actor, root, arm, sid, paths, body)
    usage = receipt.get("library_usage", {})
    if not any(e["kind"] == "read_skill" for e in events):
        # A surviving judge extract can confirm a historical read, but its order
        # cannot license demonstrative references in a different retained stream.
        evidence = load(root / "observations.json").get("evidence", {})
        for ref, row in evidence.items():
            if ref.startswith("full-read:") and row.get("skill_id") == sid:
                events.append(dict(kind="read_skill", ref=arm+"/observations.json#"+ref, session=row["session"]))
    visible = usage.get("visible")
    # Incomplete usage never qualifies as a measured decrease.
    metrics = {"calls": None, "tokens": None, "delivery": receipt.get("delivery_passed"), "quality": None}
    if receipt.get("usage_complete") is True:
        for key in ("calls", "tokens"):
            if type(receipt.get(key)) is int and receipt[key] >= 0:
                metrics[key] = receipt[key]
    return {"metrics": metrics, "events": events, "visible": sid in visible if isinstance(visible, list) else None,
            "reused": receipt.get("reused"), "receipt_ref": arm+"/execution.json#library_usage"}


def inputs_confirmed(task, root, request, materials):
    names = [name if name.startswith("inputs/") else "inputs/"+name for name in task.get("inputs", {})]
    req = [str(row.get("path", "")).replace("\\", "/") for row in request.get("resources", [])]
    if len(req) != len(names) or {path.rpartition("/workspace/")[2] for path in req} != set(names):
        return False
    for name, value in zip(names, task.get("inputs", {}).values()):
        path = root / "workspace" / name
        if not path.is_file() or path.read_bytes() != materials.material_bytes(value):
            return None
    return True


def normalize(pair, package, native_repo=None, quality=None):
    if native_repo is None:
        native_repo = next((r for p in Path(__file__).resolve().parents for r in (p,p/"SG-WGRC")
                            if (r/"pipeline/actor.py").is_file()), None)
    if not native_repo:
        raise ValueError("Provide the matching SG-WGRC source directory with --native-repo.")
    sys.path.insert(0, str(Path(native_repo).resolve()))
    from pipeline import actor, materials
    sid = next(iter(actor._packages(package)))
    paths = package_paths(package)
    task = pair.get("task", {})
    roots = {arm: Path(pair[arm]["evidence_dir"]) for arm in ("direct", "skill") if pair[arm].get("evidence_dir")}
    out = {"task_id": pair["task_id"], "skill_id": sid, "bindings": bindings(package, paths),
           "verified_paths": [], "comparable": None, "gaps": []}
    reqs, exes, inputs = {}, {}, {}
    for arm in ("direct", "skill"):
        # A missing evidence directory must never cause cwd to be searched for trial evidence.
        if arm not in roots or not roots[arm].is_dir():
            out[arm] = {"metrics": {"delivery": pair[arm].get("delivery_passed")}, "events": []}
            out["gaps"].append(f"{arm}: 原生试跑文件夹缺失。")
            continue
        root = roots[arm]
        reqs[arm] = load(root / "request.json")
        exes[arm] = load(root / "executor.json")
        inputs[arm] = inputs_confirmed(task, root, reqs[arm], materials) if reqs[arm] else None
        out[arm] = trace_arm(actor, root, arm, sid, paths,
                             (package/"SKILL.md").read_text(encoding="utf-8-sig"), pair[arm])
        if not any((root / "openclaw_transport" / f).is_file()
                   for f in ("all_session_events.jsonl", "session_events.jsonl")):
            out["gaps"].append(f"{arm}: 未找到原生工具事件。")
    if all(reqs.get(a) and exes.get(a) for a in ("direct", "skill")):
        a, b = reqs["direct"], reqs["skill"]
        mounts = b.get("learned_skills") or []
        version_match = len(mounts) == 1 and mounts[0].get("id") == sid and mounts[0].get("files") == paths
        if version_match:
            out["verified_paths"] = sorted(paths)
        # Derive the on-wire prompt, including every delivery slot, from the frozen task.
        # The two wrong requests can be byte-identical to one another.
        frozen = None
        if task.get("id") and isinstance(task.get("prompt"),str) and isinstance(task.get("deliverables"),list):
            with TemporaryDirectory() as directory:
                frozen = actor._stage(dict(task, inputs={}), None, Path(directory))
        fixed = (a.get("task_id") == b.get("task_id") == pair["task_id"]
                 and a.get("input") == b.get("input") and isinstance(a.get("input"),str)
                 and (frozen is None or (frozen["task_id"] == a["task_id"] and frozen["input"] == a["input"]))
                 and exes["direct"] == exes["skill"] and bool(exes["skill"].get("image_id"))
                 and not a.get("learned_skills") and version_match)
        out["comparable"] = False if not fixed or False in inputs.values() else (
            True if frozen and all(v is True for v in inputs.values()) else None)
    if quality:
        for arm in ("direct", "skill"):
            out[arm]["metrics"]["quality"] = quality.get(arm)
        out["quality_floor"] = quality.get("floor")
    return out
