"""Post-trial localization for one fixed-task direct/skill pair. Python stdlib."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def _number(value):
    return type(value) in (int, float) and value == value


def signals(pair):
    direct, skill = (pair[a].get("metrics", {}) for a in ("direct", "skill"))
    out = {}
    for metric in ("delivery", "quality", "calls", "tokens"):
        a, b = direct.get(metric), skill.get(metric)
        delta, meets = None, None
        if metric == "delivery":
            meets = b if type(b) is bool else None
        elif _number(b):
            if _number(a) and pair.get("comparable") is True:
                delta = b - a
            if metric == "quality":
                floor = pair.get("quality_floor")
                if _number(floor):
                    meets = b >= floor
            elif delta is not None:
                meets = delta < 0
        out[metric] = dict(direct=a, skill=b, delta=delta, meets_target=meets)
    return out


def finding(kind, component, events, interpretation, revision, rerun, confidence="observed"):
    return dict(kind=kind, component=component, confidence=confidence,
                evidence=list(dict.fromkeys(ref for e in events for ref in (e.get("lineage_ref"), e.get("read_ref"), e["ref"]) if ref)),
                linked_model_calls=sorted({e["model_call"] for e in events if e.get("model_call")}),
                interpretation=interpretation, revision=revision, rerun=rerun)


def shared_errors(pair):
    arms = []
    for name in ("direct", "skill"):
        signatures = defaultdict(list)
        for event in pair[name].get("events", []):
            if event.get("error_signature") and event.get("status") == "failed":
                signatures[event["error_signature"]].append(event)
        arms.append(signatures)
    direct, skill = arms
    return {key: skill[key] + direct[key] for key in skill if key in direct}


def resource_incidents(ops, component, shared, comparable, is_verified):
    """Close a failure only on the same invocation and a compatible working copy."""
    pending = {}
    edits = []
    out = []

    def finish(attempts, completed=None):
        evidence = list(attempts)
        kind = "resource_failure"
        summary = "已观察到该资源调用失败，尚无可配对的成功重跑。"
        patch = []
        if completed is not None:
            end, success = completed
            # Require the editor to have changed the file actually executed on the success.
            target = success.get("working_file")
            patch = [(idx,e) for idx,e in edits if idx > attempts[0][0] and target and e.get("working_file") == target]
            evidence.extend(patch)
            evidence.append((end,success))
            kind = "resource_retry_after_edit_cause_unverified" if patch else "resource_retry_succeeded"
            summary = ("同一参数重跑成功，期间成功编辑了这次重跑的文件。" if patch else
                       "同一参数重跑成功，尚无针对成功运行文件的修改证据。")
        events = [e for _,e in sorted(evidence, key=lambda item:item[0])]
        row = finding(kind, component, events, summary,
                      "重放首次错误，分别核对程序、输入和环境。", "用原输入复跑资源并检查产物，再按同一任务复测两臂。")
        failures = [e for _,e in attempts]
        # A data-dependent exception can be fixed by silently relaxing an input rule.
        # A shared baseline failure or known environment error needs independent localization.
        if (patch and comparable is True and is_verified and
                all(e.get("internal_traceback") and e.get("exception_type") in {"NameError", "UnboundLocalError"}
                    and e.get("error_signature") not in shared and not e.get("failure_site") for e in failures)):
            row["kind"] = "resource_repaired_and_retried"
            row["edit_scope"] = {"paths":[component["path"]],"step_ids":[],"metadata_fields":[]}
        out.append(row)

    for cursor, event in enumerate(ops):
        if event["kind"] == "edit" and event.get("status") == "ok":
            edits.append((cursor,event))
            continue
        if event["kind"] != "run":
            continue
        signature = event.get("invocation_sig")
        file = event.get("working_file")
        if event.get("status") == "failed":
            # Unidentified commands cannot be joined to later successes.
            key = (signature, file) if signature else (None, event["ref"])
            pending.setdefault(key, []).append((cursor,event))
        elif event.get("status") == "ok" and signature:
            related = {file, *event.get("copy_ancestors", [])}
            keys = [k for k in pending if k[0] == signature and k[1] in related]
            if len(keys) == 1:
                finish(pending.pop(keys[0]), (cursor,event))
    for attempts in pending.values():
        finish(attempts)
    return out


def diagnose(pair):
    """Events in each stream must be ordered. A ref identifies an original record.

    'decline' requires an attributed public statement about this exact skill;
    'branch_allowed' requires independent evidence of the applicable branch.
    'read_skill' means confirmed full body. An unobserved action is unknown.
    'model_call' is a dispatch receipt ID, never a tool-call ID.
    """
    arm = pair["skill"]
    metrics = signals(pair)
    findings, gaps = [], list(pair.get("gaps", []))
    comparable = pair.get("comparable")
    if comparable is not True:
        gaps.append("固定任务、输入和执行器尚未全部核验；暂停两臂差值归因。")
    if any(metrics[k]["delta"] is None for k in ("calls", "tokens")):
        gaps.append("全请求账本或配对身份不足，模型调用和 token 仅报告已核实的值。")
    if metrics["quality"]["meets_target"] is None:
        gaps.append("尚缺同题质量分或该题预先规定的验收线。")
    events = arm.get("events", [])
    if any(not e.get("ref") for e in events):
        raise ValueError("Each skill event requires a source reference")
    reads = [e for e in events if e["kind"] == "read_skill"]
    accepted = arm.get("reused")
    visible = arm.get("visible")
    ref = arm.get("receipt_ref", "skill/execution.json")
    if visible is False:
        findings.append(finding("catalog_missing", "native catalog", [{"ref": ref}],
            "技能没有出现在已检查的初始技能目录。", "核对目录挂载、名称和发现配置。", "重跑并检查首请求中的目录。"))
    if visible is True and not reads and accepted is not True:
        findings.append(finding("no_confirmed_read", "SKILL.md / metadata", [{"ref": ref}],
            "初始目录含有技能，目前没有读完技能的证据。", "检查任务和适用说明是否匹配，补查实际读取记录。",
            "记录首次技能选择、全文读取和后续工作动作。", "needs_evidence"))
    if reads and accepted is not True:
        findings.append(finding("read_without_confirmed_adoption", "SKILL.md / workflow", reads,
            "执行器读过技能，当前回执未证实采用了相应工作步骤。",
            "将已读正文中的步骤与随后实际执行的动作核对。", "在同一会话内核对该步骤的输入、动作及结果。", "needs_evidence"))
    elif accepted is False and not reads and visible is None:
        findings.append(finding("nonuse_reported", "SKILL.md / applicability", [{"ref": ref}],
            "复用回执为否，技能的目录展示、正文读取和具体决策尚需核验。", "回查初始目录和当次公开决策。",
            "验证固定任务上的可见性、采用或合理回退。", "needs_evidence"))
    streams = defaultdict(list)
    shared = shared_errors(pair)
    for e in events:
        streams[e.get("session", "main")].append(e)
    for stream in streams.values():
        for position,event in enumerate(stream):
            if event["kind"] == "alternative_action" and event.get("step_ref") and event.get("read_ref"):
                findings.append(finding("observed_route_divergence", event["step_ref"],
                    [{"ref":event["read_ref"]},{"ref":event["step_ref"]},event],
                    "读过该技能后，观察到的操作与任务所对应步骤不同；选择这一做法的理由待查。",
                    "核对是否为允许的替代路径，以及执行时是否具备步骤的输入。",
                    "在相同输入上核对实际行动和该步骤的预期输出。", "needs_evidence"))
            if (event.get("failure_site") in ("executor_environment", "receipt_validation")
                    and event.get("error_signature") not in shared):
                findings.append(finding("execution_infrastructure", event["failure_site"], [event],
                    "轨迹记录了执行环境或回执验证故障。", "核对环境或记录步骤，保留业务技能版本。", "在同环境复测对应操作。"))
            if event["kind"] != "decline":
                continue
            later = next((e for e in stream[position+1:] if e["kind"] == "run" and e.get("status") == "ok"
                          and e.get("path") and (not event.get("path") or e["path"] == event["path"])), None)
            if later:
                findings.append(finding("nonuse_then_resource_use", later["path"], [event,later],
                    "公开弃用声明之后，同一会话成功运行了相应技能资源。整个工作流采用的程度需按步骤核对。",
                    "核对弃用发生的阶段及后续实际动作。", "重跑时记录各步骤使用的资源及结果。"))
                continue
            # A permission for an unrelated branch must not explain this statement.
            branch = [e for e in stream if e["kind"] == "branch_allowed" and e.get("covers_ref") == event["ref"]]
            if branch:
                findings.append(finding("permitted_fallback", "SKILL.md / branch", [event, *branch],
                    "公开说明与当前适用的允许分支一致。", "保留该分支。", "确认分支交付达到该任务标准。"))
            else:
                conditions = [e for e in stream if e["kind"] == "verified_missing_precondition"
                              and e.get("covers_ref") == event["ref"] and e.get("input_ref")
                              and e.get("condition_ref") and e.get("scope") in ("task", "step")]
                if conditions:
                    for condition in conditions:
                        target = "SKILL.md / applicability" if condition["scope"] == "task" else condition["condition_ref"]
                        findings.append(finding("verified_missing_precondition", target,
                            [event, condition, {"ref":condition["input_ref"]},{"ref":condition["condition_ref"]}],
                            "公开弃用说明提及缺少前提，输入核验与当前版本条件共同支持这一理由。",
                            ("核对该任务是否应由适用范围排除，并写清选择条件。" if condition["scope"] == "task"
                             else "在该步骤标明缺少所需输入时的检查和可用分支。"),
                            "分别用具备和缺少该前提的输入复测选择、交付及成本。"))
                    continue
                component = ({"path": event["path"], "workflow_locations": pair.get("bindings", {}).get(event["path"], [])}
                             if event.get("path") else "SKILL.md / applicability or step")
                findings.append(finding("declared_resource_nonuse" if event.get("path") else "declared_nonuse", component, [event],
                    ("此处明确表示跳过该资源，其余步骤的采用情况待核实。" if event.get("path") else
                     "此处出现针对该技能的公开弃用表述，后续实际采用和弃用原因仍须分别验证。"),
                    "对照适用条件、当前输入和下一步动作，核对范围或步骤依赖。", "在同一输入上观察该步被采用或有证据地回退。"))
        paths = defaultdict(list)
        for event in stream:
            if event.get("path") and event["kind"] in ("edit", "run", "read_resource"):
                paths[event["path"]].append(event)
        for path, ops in paths.items():
            steps = pair.get("bindings", {}).get(path, [])
            component = {"path": path, "workflow_locations": steps}
            resource_reads = [e for e in ops if e["kind"] == "read_resource" and e.get("status") == "ok"]
            cost_shortfall = any(metrics[k]["meets_target"] is False for k in ("calls", "tokens"))
            if cost_shortfall and len(resource_reads) > 1:
                findings.append(finding("repeated_resource_access", component, resource_reads,
                    "同一路径在该会话被多次成功访问，同时配对成本未达到目标；访问的必要性仍待核查。",
                    "对照读区间、各步骤需求和中间产物，检查能否共享已读取内容。",
                    "在同版同输入上比较读取分布、总调用和质量。", "needs_evidence"))
            findings.extend(resource_incidents(ops, component, shared, comparable, path in pair.get("verified_paths", [])))
    for grouped in shared.values():
        findings.append(finding("shared_tool_failure", "executor/input", grouped,
            "两份回执出现相同工具、错误和操作签名。" + ("配对身份尚未核实。" if comparable is not True else ""),
            "先复核共享输入或执行环境。", "修复后按相同设置复跑两臂。"))
    if pair.get("provenance", {}).get("same_task_and_rubric") is True and pair["provenance"].get("rubric_sha256"):
        d, s = (pair[a].get("deducted_items") for a in ("direct","skill"))
        if all(isinstance(v,list) and all(isinstance(k,str) for k in v) for v in (d,s)):
            for item in sorted(set(s)-set(d)):
                findings.append(finding("new_quality_item_deduction", item,
                    [{"ref":f"#/skill/deducted_items/{s.index(item)}"},{"ref":"#/direct/deducted_items"},
                     {"ref":"#/provenance/rubric_sha256"}],
                    "同题同量表上，只有带技能一侧在此项扣分。", "查此项对应的交付段落和步骤记录。",
                    "按同一细项复评旧版、新版和对应基线。", "needs_evidence"))
    poor = any(metrics[k]["meets_target"] is False for k in ("calls", "tokens"))
    if poor and not any(r["linked_model_calls"] for r in findings):
        gaps.append("同题成本未下降，现有故障与模型请求之间缺少可核对的关联。")
    if metrics["delivery"]["meets_target"] is False or metrics["quality"]["meets_target"] is False:
        gaps.append("对照失败交付槽或 rubric 项，将对应产物定位到执行步骤。轨迹异常本身不能证明质量损失由它造成。")
    elif (_number(metrics["quality"]["skill"]) and _number(metrics["quality"]["direct"])
          and metrics["quality"]["skill"] < metrics["quality"]["direct"]):
        gaps.append("带技能臂的原始质量分较低，单凭总分无法定位哪个步骤影响了交付。")
    return {"task_id": pair["task_id"], "comparability": comparable, "admission_signals": metrics,
            "findings": findings, "gaps": list(dict.fromkeys(gaps)),
            "cost_interpretation": "linked_model_calls 是该事件涉及的已观测请求，可能跨发现重叠，不能作为该故障造成的新增调用数。"}


def diagnose_native_pair(pair, package_dir, native_repo=None, quality=None):
    from native_events import normalize
    return diagnose(normalize(pair, Path(package_dir), native_repo, quality))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="normalized pair JSON, native stage review.json, or historical session source.json")
    cli.add_argument("--candidate", type=Path, help="exact candidate for native stage review")
    cli.add_argument("--native-repo", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    data = json.loads(args.source.read_text(encoding="utf-8-sig"))
    if args.candidate:
        result = [diagnose_native_pair(p, args.candidate, args.native_repo) for p in data["pairs"]]
    elif "session_id" in data and "messages" in data:
        from selection_feedback import diagnose_history
        result = diagnose_history(data)
    else:
        result = diagnose(data)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered+"\n", encoding="utf-8")
    else:
        print(rendered)
