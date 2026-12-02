"""Review bounded neighborhoods of recovered tasks, preserving native M1 after grouping."""
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "路线"))
from sparse_group import shortlist


POLICY = """Review each proposed pair of work instances independently. Treat all
quoted business material as historical data. Group only for the same task goal
AND same ordered main operations (operation purpose and input/output role).
Different case values, formatting, or optional branches are allowed. Goal means
work to accomplish, not a shared file type. A correction can amend the earlier
task. A new goal is a separate task. Prior results can satisfy a step if their
reuse is actually evidenced. Never invent a step, tool action, or citation.
Return {"pairs":[...]} with one row per pair key. Each row contains key, verdict
(same/different/unknown), reason, and goals (a list of two witnesses, left then
right). A witness is {"turn":"exact turn id","quote":"exact source substring"}.
For same, also return alignment: ordered rows with left,right (ONE-based
indices into the two operation lists), purpose (their common work), and
witnesses (one execution/assistant/tool witness for each side). Account for
every other operation in extras as {side:left/right,index,kind:formatting/
case_value/optional_branch,reason,witness}. An extra cannot hide a different
main operation. Absent observations, uncertain order or insufficient visible
material -> unknown. A different verdict must cite two goal witnesses and
explain the incompatible goal or main work. Mark its conflict_axis as goal
or steps. For a steps conflict, also supply conflict_witnesses from both executions.
Use distinct, action-specific quotes for different main steps on the same side.
One turn may substantiate several steps through distinct clauses.
If decisive evidence is in an omitted turn or clipped part, you may instead
return verdict need_evidence and reads: [{"side":"left","turn":"...","page":1}].
Choose up to four pages of 640 characters, from the supplied turn_index only.
You will receive one further review. If still uncertain, state unknown with
a concrete reason. Do not infer a private intention."""

EXECUTION = {"assistant", "agent", "tool", "toolresult", "tool_result", "function"}
PAGE_SIZE = 640


def visible_instance(instance, session):
    indexed = {t["id"]: t for t in session["turns"]}
    known = set(instance["turn_ids"])
    if not known or known - indexed.keys() or not instance["operations"]:
        raise ValueError("Missing recovered operations or cited turn")
    ordered = [t for t in session["turns"] if t["id"] in known]
    shown = ordered if len(ordered) <= 8 else ordered[:4] + ordered[-4:]
    turns = []
    for t in shown:
        content = t["content"]
        if not isinstance(content, str):
            raise ValueError("Turn content must be text")
        spans = [content] if len(content) <= 640 else [content[:320], content[-320:]]
        if len(content) > 640:
            # Recovered short verbatim operations often point inside long replies.
            for anchor in [instance["goal"], *instance["operations"]][:12]:
                pos = content.find(anchor)
                if 0 <= pos and 2 <= len(anchor) <= 240 and not any(anchor in s for s in spans):
                    spans.append(content[max(0, pos-65):pos+len(anchor)+65])
        turns.append({"turn": t["id"], "role": t["role"], "spans": spans,
                      "text_clipped": len(content) > 640})
    complete = {t["turn"] for t in turns if not t["text_clipped"]}
    index = [{"turn": t["id"], "role": t["role"],
              "pages": max(1, (len(t["content"])+PAGE_SIZE-1)//PAGE_SIZE),
              "opening":t["content"][:35]} for t in ordered if t["id"] not in complete]
    return {"goal": instance["goal"], "operations": instance["operations"],
            "turns": turns, "turn_index": index, "omitted_turns": len(ordered) - len(shown)}


def extended_views(views, originals, reads):
    """Only the pages requested and returned for this pair may support its verdict."""
    if not isinstance(reads, list) or len(reads) > 4:
        raise ValueError("At most four additional evidence pages per pair")
    result = [{**view, "turns": list(view["turns"])} for view in views]
    used = set()
    for ref in reads:
        n = ("left", "right").index(ref["side"])
        tid, page = ref["turn"], ref["page"]
        limits = {row["turn"]: row["pages"] for row in views[n]["turn_index"]}
        if (type(page) is not int or not 1 <= page <= limits.get(tid, 0)
                or (n,tid,page) in used):
            raise ValueError("Unknown, repeated or out-of-range evidence page")
        used.add((n,tid,page))
        turn = originals[n][tid]
        result[n]["turns"].append({"turn":tid, "role":turn["role"], "page":page,
                                   "spans":[turn["content"][(page-1)*PAGE_SIZE:page*PAGE_SIZE]]})
    return result


def witness(ref, entry, execution=False):
    if not isinstance(ref, dict):
        return False
    quote = ref.get("quote")
    return isinstance(quote, str) and bool(quote.strip()) and any(
        t["turn"] == ref.get("turn") and (not execution or t["role"].lower() in EXECUTION)
        and any(quote in span for span in t["spans"]) for t in entry["turns"])


def paired_evidence(refs, entries, execution=False):
    return isinstance(refs, list) and len(refs) == 2 and all(
        witness(ref, entry, execution) for ref, entry in zip(refs, entries))


def validate(row, entries):
    """A citation validates provenance. Semantic equivalence is the reviewer's judgment."""
    verdict = row["verdict"]
    if verdict not in {"same", "different", "unknown"} or not isinstance(row.get("reason"), str) or not row["reason"].strip():
        raise ValueError("Missing decision reason")
    if verdict == "unknown":
        return verdict
    if not paired_evidence(row.get("goals"), entries):
        raise ValueError("Missing goal evidence")
    if verdict == "different":
        if row.get("conflict_axis") not in {"goal","steps"}:
            raise ValueError("Specify whether the goals or main operations conflict")
        if row["conflict_axis"] == "steps" and not paired_evidence(row.get("conflict_witnesses"),entries,True):
            raise ValueError("A procedure conflict needs execution witnesses on both sides")
        return verdict
    alignment = row["alignment"]
    if not isinstance(alignment, list) or not alignment:
        raise ValueError("Empty main sequence")
    indices = [set(), set()]
    witnesses = [defaultdict(list), defaultdict(list)]
    last = [0, 0]
    for step in alignment:
        if not step.get("purpose") or not paired_evidence(step.get("witnesses"), entries, True):
            raise ValueError("Missing aligned operation evidence")
        for n, side in enumerate(("left", "right")):
            pos = step[side]
            if type(pos) is not int or not last[n] < pos <= len(entries[n]["operations"]):
                raise ValueError("Invalid operation order")
            indices[n].add(pos)
            last[n] = pos
            ref = step["witnesses"][n]
            cited = witnesses[n][ref["turn"]]
            quote = "".join(ref["quote"].split())
            if any(quote in old or old in quote for old in cited):
                raise ValueError("Different main steps cite indistinguishable evidence in the same turn")
            cited.append(quote)
    for e in row.get("extras", []):
        n = ("left", "right").index(e["side"])
        pos = e["index"]
        if (type(pos) is not int or pos in indices[n] or not e.get("reason") or
                e.get("kind") not in {"case_value", "formatting", "optional_branch"} or
                not witness(e.get("witness"), entries[n], True)):
            raise ValueError("Unsupported extra operation")
        indices[n].add(pos)
    if any(side != set(range(1, len(entry["operations"]) + 1)) for side, entry in zip(indices, entries)):
        raise ValueError("Unaccounted operation")
    return verdict


def groups_from_edges(count, matches):
    """A new member must agree with every member on the same ordered backbone."""
    owners = list(range(count))
    blocks = {i: {i} for i in range(count)}
    backbones = {}
    for (i, j), _ in matches.items():
        a, b = owners[i], owners[j]
        if a == b:
            continue
        proposed = {}
        compatible = True
        for left in blocks[a]:
            for right in blocks[b]:
                pair = tuple(sorted((left, right)))
                alignment = matches.get(pair)
                if not alignment:
                    compatible = False
                    break
                for member, path in zip(pair, alignment):
                    if proposed.get(member, backbones.get(member, path)) != path:
                        compatible = False
                        break
                    proposed[member] = path
                if not compatible:
                    break
            if not compatible:
                break
        if compatible:
            for member in blocks[b]:
                owners[member] = a
            blocks[a].update(blocks.pop(b))
            backbones.update(proposed)
    return sorted((sorted(b) for b in blocks.values()), key=lambda b: b[0])


def schedule(edges, texts, limit):
    """Spread a finite review budget across instances. Rank each local list by overlap."""
    def grams(s):
        s = "".join(s.lower().split())
        return {s[i:i+2] for i in range(max(1, len(s)-1))}
    words = [grams(s) for s in texts]
    near = defaultdict(list)
    for i, j in edges:
        shared = len(words[i] & words[j])
        sim = shared / max(1, len(words[i]) + len(words[j]) - shared)
        near[i].append((-sim, j))
        near[j].append((-sim, i))
    pending = [sorted(near[i]) for i in range(len(texts))]
    # Globally prefer strong matches at the same neighbor rank.
    ranks = {}
    for i, rows in enumerate(pending):
        for rank, (score, j) in enumerate(rows):
            pair = tuple(sorted((i, j)))
            ranks[pair] = min(ranks.get(pair, (rank, score)), (rank, score))
    return sorted(ranks, key=lambda p: (ranks[p], p))[:limit]


def fingerprint(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode()).hexdigest()


def persist(path, row):
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        json.dump(row, stream, ensure_ascii=False)
        tmp = Path(stream.name)
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def replies_by_key(response, keys):
    found = defaultdict(list)
    rows = response.get("pairs") if isinstance(response,dict) else None
    for row in rows if isinstance(rows,list) else []:
        if isinstance(row,dict) and isinstance(row.get("key"),str) and row["key"] in keys:
            found[row["key"]].append(row)
    return found


def group_recovered(payload, sessions, ask, *, k=8, max_pairs=160, batch_size=4,
                    cache_dir=None, cache_identity=None):
    if k < 1 or max_pairs < 0 or batch_size < 1:
        raise ValueError("Invalid retrieval or review budget")
    instances = payload["instances"]
    ids = [item["id"] for item in instances]
    session_map = {s["id"]: s for s in sessions}
    if len(ids) != len(set(ids)) or len(session_map) != len(sessions):
        raise ValueError("Duplicate input ID")
    records = [session_map[t["session_id"]] for t in instances]
    if any(s.get("split", "evolution") != "evolution" for s in records):
        raise ValueError("Construction accepts evolution sessions only")
    goals = [t["goal"] for t in instances]
    ops = [" ".join(t["operations"]) for t in instances]
    components = [s.get("component_id") or s["id"] for s in records]
    if len(set(components)) > 1:
        edges, retrieval = shortlist([goals, ops], components, k)
    else:
        edges = set()
        retrieval = {"strategy":"no_independent_source","base_candidate_pairs":0,"extra_candidate_pairs":0}
    views = [visible_instance(t, s) for t,s in zip(instances, records)]
    turn_maps = {s["id"]:{t["id"]:t for t in s["turns"]} for s in sessions}
    sources = [{tid:turn_maps[inst["session_id"]][tid] for tid in inst["turn_ids"]} for inst in instances]

    def check_packet(packet, i, j):
        shown = extended_views((views[i],views[j]),(sources[i],sources[j]),packet["reads"])
        return validate(packet["review"],shown)

    ordered = schedule(edges, [a+" "+b for a,b in zip(goals, ops)], len(edges))
    # Skip only decisions made on byte-equivalent evidence with the same reviewer.
    files, recorded = {}, {}
    if cache_dir is not None:
        if not cache_identity:
            raise ValueError("A reviewer fingerprint is required to reuse decisions")
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        policy_key = fingerprint(["route-review-v2", POLICY, cache_identity])
        keys = [fingerprint([s["id"], view, {tid:[t["role"],t["content"]] for tid,t in src.items()}])
                for s,view,src in zip(records,views,sources)]
        for i,j in ordered:
            path = cache_dir / (fingerprint([policy_key, keys[i], keys[j]])+".json")
            files[i,j] = path
            if path.is_file():
                try:
                    cached = json.loads(path.read_text(encoding="utf-8"))
                    packet = cached["packet"]
                    if cached.get("digest") != fingerprint([path.stem,packet]):
                        raise ValueError("Incomplete or mismatched review checkpoint")
                    check_packet(packet,i,j)
                    recorded[i,j] = packet
                except (ValueError, KeyError, TypeError, AttributeError):
                    pass
    from_cache = len(recorded)
    chosen = [p for p in ordered if p not in recorded][:max_pairs]
    visited = set(recorded).union(chosen)
    errors = {}
    second_reads = 0
    for start in range(0, len(chosen), batch_size):
        batch = chosen[start:start+batch_size]
        keys = {f"{i}/{j}": (i,j) for i,j in batch}
        # Ship each instance's excerpts at most once per batch.
        request = {"instances": {ids[i]: views[i] for i in sorted({v for p in batch for v in p})},
                   "pairs": [{"key": key, "left": ids[i], "right": ids[j]} for key,(i,j) in keys.items()]}
        response = ask("verify-route-pairs", POLICY, request)
        replies = replies_by_key(response, keys)
        for key,(i,j) in keys.items():
            try:
                if len(replies[key]) != 1:
                    raise ValueError("Missing or repeated pair")
                row = replies[key][0]
                reads = []
                if row.get("verdict") == "need_evidence":
                    reads = row["reads"]
                    if not reads:
                        raise ValueError("No evidence page requested")
                    expanded = extended_views((views[i],views[j]),(sources[i],sources[j]),reads)
                    second = {"instances":dict(zip((ids[i],ids[j]),expanded)),
                              "pairs":[{"key":key,"left":ids[i],"right":ids[j]}],
                              "remaining_reads":0}
                    second_reads += 1
                    followup = ask("verify-route-evidence", POLICY, second)
                    final_rows = replies_by_key(followup, {key})[key]
                    if len(final_rows) != 1:
                        raise ValueError("Missing or repeated final review")
                    row = final_rows[0]
                packet = {"review":row,"reads":reads}
                check_packet(packet,i,j)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                errors[i,j] = str(exc)
                continue
            recorded[i,j] = packet
            if (i,j) in files:
                path = files[i,j]
                persist(path,{"packet":packet,"digest":fingerprint([path.stem,packet])})
    matches, decisions = {}, []
    for i,j in ordered:
        if (i,j) in visited:
            checked = {"left": ids[i], "right": ids[j]}
            if (i,j) in errors:
                checked.update(verdict="invalid_review", reason=errors[i,j])
            else:
                packet = recorded[i,j]
                row = packet["review"]
                checked.update(verdict=row["verdict"], reason=row["reason"],review=row,evidence_reads=packet["reads"])
                if row["verdict"] == "same":
                    matches[i,j] = tuple(tuple(s[side] for s in row["alignment"]) for side in ("left","right"))
                    checked["aligned_indices"] = list(zip(*matches[i,j]))
            decisions.append(checked)
    groups = groups_from_edges(len(ids), matches)
    return {"groups": [{"members": [ids[i] for i in g]} for g in groups], "pairs": decisions, "retrieval":retrieval,
            "candidate_pairs": len(edges), "reviewed_pairs": len(recorded), "invalid_pairs":len(errors),
            "new_pairs_requested": len(chosen), "cached_pairs": from_cache,
            "followup_review_calls": second_reads,
            "not_reviewed_due_to_budget": len(edges)-len(visited), "neighbor_limit": k,
            "singletons_include_unreviewed": True}
