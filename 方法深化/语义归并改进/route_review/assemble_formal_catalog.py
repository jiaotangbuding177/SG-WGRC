"""Assemble a local catalog from completed Codex card and cross-card reviews.

The cross-card ledger records procedure families and individual pair decisions
within each family. Each accepted merge must be explicit for every pair in the
resulting group. Individual variants keep their own source-linked step cards.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(data.encode("utf8")).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def write(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    pending.replace(path)


def write_index(path, routes):
    def field(value):
        return " ".join(value.split()).replace("|", r"\|")

    table = [
        "# 本轮方法级复用工作流",
        "",
        f"共 {len(routes)} 条，经模型逐源复核，未做技能保留检验。操作链展示代表卡中的共同步骤。独立来源数按来源索引中的来源组去重计算。",
        "",
        "| 名称 | 共同交付目标 | 核心操作链 | 独立来源数 |",
        "|---|---|---|---:|",
    ]
    for workflow in routes:
        card = workflow["representative_card"]
        chain = " → ".join(field(step["operation"]) for step in card["steps"])
        table.append(f"| {field(card['title'])} | {field(card['goal'])} | {chain} | {workflow['independent_source_components']} |")
    table.extend(["", "[完整工作流、适用条件与来源记录](formal_workflows.json)", ""])
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(table), encoding="utf8")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--ledger", type=Path, required=True)
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source-index", type=Path, required=True)
    a = p.parse_args()
    originals = load(a.catalog)["workflows"]
    origins = {v["source_id"]: v["component_id"] for v in load(a.source_index)["sources"]}
    catalog_ids = {card["workflow_id"] for card in originals}
    require(len(catalog_ids) == len(originals), "Duplicate source cards")
    cards = {}
    source_refs = {}
    gate = Counter()
    for card in originals:
        key = card["workflow_id"]
        rec = load(a.ledger / (key + ".json"))
        require(rec["source_card_sha256"] == digest(card), "Stale single-card review")
        require(rec["decision"] in {"pass", "revised", "hold"}, "Unknown review label")
        gate[rec["decision"]] += 1
        if rec["decision"] == "hold":
            require(rec["reviewed_card"] is None, "Held card must not be admitted")
            continue
        approved = rec["reviewed_card"]
        require(approved["workflow_id"] == key, "Changed single-card identity")
        cards[key] = approved
        source_refs[key] = {"workflow_id": key, "source_card_sha256": digest(card),
                            "reviewed_card_sha256": digest(approved),
                            "review_record": os.path.relpath(a.ledger / (key + ".json"), a.out)}

    decisions = load(a.review)
    facets = decisions["cards"]
    require(facets.keys() == cards.keys(), "Cross-card review coverage mismatch")
    for key, facet in facets.items():
        require(digest(cards[key]) == facet["reviewed_card_sha256"], "Cross-card evidence changed")
        require(facet["family"].strip() and facet["scope"].strip(), "Missing family or scope")
    detailed = {}
    for row in decisions["pair_checks"]:
        x, y = sorted(row["pair"])
        require(x != y and x in cards and y in cards and (x, y) not in detailed,
                "Unknown or repeated pair")
        require(row["decision"] in {"same", "distinct"} and row["reason"].strip(),
                "Missing pair rationale")
        detailed[x, y] = row
    pairs = []
    neighbors = defaultdict(set)
    for x, y in combinations(sorted(cards), 2):
        row = detailed.get((x, y))
        family_match = facets[x]["family"] == facets[y]["family"]
        require(not family_match or row, "Missing individual comparison within a review family")
        if row:
            why = row["reason"]
            same = row["decision"] == "same"
            if same:
                neighbors[x].add(y)
                neighbors[y].add(x)
        else:
            why = [facets[x]["scope"], facets[y]["scope"]]
            same = False
        pairs.append({"pair": [x, y], "decision": "same" if same else "distinct",
                      "basis": "detailed_review" if row else "incompatible_procedural_scopes",
                      "rationale": why})

    routes = []
    assigned = set()
    for key in sorted(cards):
        if key in assigned:
            continue
        group = sorted({key} | neighbors[key])
        require(all({x} | neighbors[x] == set(group) for x in group),
                "Conflicting cross-card decisions; adjudicate before admission")
        assigned.update(group)
        representative = min(group, key=lambda x: (-len(cards[x]["source_ids"]), -len(cards[x]["steps"]), x))
        base = cards[representative]
        sources = sorted({s for x in group for s in cards[x]["source_ids"]})
        require(all(origins.get(source) for source in sources), "Missing source-component mapping")
        routes.append({
            "workflow_id": "R-" + digest(group)[:16], "title": base["title"],
            "review_family": facets[representative]["family"],
            "representative_card": base, "member_card_ids": group,
            "alternative_titles": sorted({cards[x]["title"] for x in group} - {base["title"]}),
            "additional_source_cards": [cards[x] for x in group if x != representative],
            "source_candidate_refs": [source_refs[x] for x in group],
            "source_ids": sources,
            "independent_source_components": len({origins[s] for s in sources}),
        })
    counts = {"emitted_cards": len(originals), "single_card_reviews": dict(gate),
              "passed_or_revised_cards": len(cards), "pairs_screened": len(pairs),
              "pairs_with_detailed_comparison": len(detailed),
              "distinct_routes_after_deduplication": len(routes),
              "redundant_cards": len(cards) - len(routes)}
    provenance = {"source_candidate_catalog": os.path.relpath(a.catalog, a.out),
                  "source_catalog_sha256": digest(originals), "cross_review_sha256": digest(decisions)}
    a.out.mkdir(exist_ok=True, parents=True)
    write(a.out / "dedup_ledger.json", {**provenance, "summary": counts, "pairs": pairs})
    write(a.out / "formal_workflows.json", {**provenance, "summary": counts,
          "review_type": "Model-based source-evidence and cross-card review",
          "scope": "方法级复用工作流，经模型逐源复核，未做技能保留检验",
          "workflows": routes})
    legacy = []
    for route in routes:
        representative = route["representative_card"]
        legacy.append({
            "id": route["workflow_id"], "name": route["title"],
            "category": route["review_family"], "source_ids": route["source_ids"],
            "steps": [s["operation"] for s in representative["steps"]],
            "conditions": representative["conditions"], "library_status": "candidate",
            "member_card_ids": route["member_card_ids"], "aliases": route["alternative_titles"],
        })
    write(a.out / "ROUTES.json", {
        "schema": "reviewed-m1-routes-v1", "source_count": len({s for r in routes for s in r["source_ids"]}),
        "source_count_basis": "distinct sources supporting admitted routes",
        "qualification": "Method-level, model-reviewed workflows. Skill retention has not been tested.",
        "evidence_catalog": "formal_workflows.json", "routes": legacy,
    })
    write_index(a.out / "正式工作流清单.md", routes)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
