"""Locate feedback about skill selection in public user and assistant turns."""
import re


SLUG = r"([a-z][a-z0-9_.-]{0,79})"
QUOTE = r"[`“'\"「]?"
CLOSE = r"[`”'\"」]?"
USE = r"(?:没(?:有)?(?:使用|采用|调用|用)|未(?:使用|采用|调用)|不(?:使用|采用|调用|用))\s*"
LABEL = r"(?:这个|那个|这项|该)?\s*(?:技能|skill\b|工作流|workflow\b)"
EXPECTED = [re.compile(pattern, re.I) for pattern in [
    USE + QUOTE + SLUG + CLOSE + r"\s*" + LABEL,
    USE + LABEL + r"\s*[`“'\"「]" + SLUG + CLOSE,
    r"why (?:did(?:n't| you not)|haven't) (?:you )?(?:use|follow) (?:the )?" + QUOTE + SLUG
    + CLOSE + r"\s+(?:skill|workflow)\b"]]
SIMILAR = re.compile(r"(?:描述|说明).{0,12}(?:一模一样|完全相同|高度相似|差不多|非常相似)|"
                     r"descriptions? (?:were |are |looked )?(?:almost |nearly )?(?:identical|the same)",re.I)
ORDER = re.compile(r"(?:拿了|选了|选择了|挑了)(?:列表里|目录里)?(?:排在?|位于)?(?:前面|前列|第一)(?:的)?(?:那个|个|项)?|"
                   r"I (?:picked|chose|selected) (?:the )?first\b",re.I)
PREVIOUS = re.compile(r"(?:之前|此前|先前|刚才)(?:实际|确实)?(?:使用|调用|选|用)了\s*" +
                      QUOTE + SLUG + CLOSE, re.I)
LATER = re.compile(r"(?:这次|后来|随后)(?:实际|已经)?(?:改用|使用|调用|选用|用)(了?)\s*" +
                   QUOTE + SLUG + CLOSE + r"\s*(?:技能|skill)?([^。！!?？\n]{0,18})",re.I)
AFFIRMED = re.compile(r"(?:我(?:实际|确实)?(?:调用|使用|用)的是|I (?:did use|used|ran))\s*(?:the )?" +
                      QUOTE + SLUG + CLOSE + r"\s*(?:技能|skill|工作流|workflow)", re.I)
MANUAL = re.compile(r"(?:却|反而|改为|转成)(?:自作主张|自行|自己)?(?:手写|重写|重新写)了(?:一个|脚本|程序)",re.I)
HYPOTHETICAL = re.compile(r"(?:如果|假如|假设|例如|比如|^若|^if\b|for example|^>)",re.I)


def positive_clauses(text):
    # Ignore examples, hypothetical clauses, and quoted block excerpts.
    return [c.strip() for c in re.split(r"[\n。！？!?]+", text)
            if c.strip() and not HYPOTHETICAL.search(c)]


def match_one(pattern, clauses):
    for clause in clauses:
        match = pattern.search(clause)
        if match and not re.search(r"(?:没(?:有)?|并非|并不|不会|not)\s*$",clause[:match.start()],re.I):
            return match
    return None


def selection_claim(user, assistant=None):
    """The assistant response is a reported explanation. It never proves actual tool use."""
    goal = next((m for pat in EXPECTED if (m:=match_one(pat,positive_clauses(user["content"])))), None)
    if not goal:
        return None
    expected = goal.group(1)
    claim = {"kind":"selection_challenged", "expected_skill":expected,
             "confidence":"user_report", "component":"skill selection",
             "evidence":[{"role":"user","turn":user["id"],"quote":goal.group()}],
             "actual_skill_use":None, "causal_attribution":None, "automatic_revision":False,
             "revision":"核对实际展示的技能目录、读取和调用记录。"}
    if not assistant:
        return claim
    text = positive_clauses(assistant["content"])
    reason = next(((a,b) for clause in text if (a:=match_one(SIMILAR,[clause]))
                   and (b:=match_one(ORDER,[clause])) and abs(a.start()-b.start()) <= 180),None)
    prior, later = match_one(PREVIOUS,text), match_one(LATER,text)
    affirmed = match_one(AFFIRMED,text)
    manual = next((m for clause in text if expected.casefold() in clause.casefold() and (m:=match_one(MANUAL,[clause]))),None)
    if reason:
        claim.update(kind="reported_catalog_ambiguity",component="SKILL.md / description and task scope",
                     revision="比对当时两个候选的描述、触发范围与排序。只有确认会导致混淆时才试改，再用同任务和相近反例复跑。")
        supports = list(reason)
    elif prior and prior.group(1).casefold() != expected.casefold():
        claim.update(kind="reported_alternative_selection",component="skill selection / skill identity",
                     reported_earlier_skill=prior.group(1),
                     revision="核对用户使用的技能名称与执行目录中的名称或别名，再查实际读取和工具回执。")
        supports = [prior]
        if (later and later.group(2).casefold() != prior.group(1).casefold()
                and (later.group(1) or re.search(r"(?:处理的|完成了|做完了)",later.group(3)))):
            claim["reported_later_skill"] = later.group(2)
            supports.append(later)
    elif affirmed and affirmed.group(1).casefold() == expected.casefold():
        claim.update(kind="reported_use_disputes_challenge",component="verification of skill use",
                     revision="用户质疑未采用，执行者称已经使用。检查实际调用路径、工具返回值和当时的技能版本。")
        supports = [affirmed]
    elif manual:
        claim.update(kind="reported_manual_reimplementation",component="workflow / reusable resource",
                     revision="查当时可用的资源、技能是否读过、手写程序与现有资源的输入条件，验证这一步能否复用。")
        supports = [manual]
    else:
        return claim
    claim["confidence"] = "self_report"
    claim["evidence"].extend({"role":"assistant","turn":assistant["id"],"quote":m.group()} for m in supports)
    return claim


def diagnose_history(source):
    """Scan adjacent archived turns. The dataset may lack original reply-to links."""
    rows = source["messages"]
    findings = []
    for i,user in enumerate(rows):
        if user.get("role") != "user" or not isinstance(user.get("content"),str):
            continue
        candidate = rows[i+1] if i+1 < len(rows) else {}
        assistant = candidate if candidate.get("role") == "assistant" and isinstance(candidate.get("content"),str) else None
        result = selection_claim(user,assistant)
        if result:
            findings.append(result)
    return {"source_id":source["session_id"], "scope":"single historical session",
            "native_reply_link_verified":source.get("native_reply_to_verified") is True,
            "native_event_identity_verified":source.get("historical_event_identity_verified") is True,
            "paired_performance":None, "findings":findings}
