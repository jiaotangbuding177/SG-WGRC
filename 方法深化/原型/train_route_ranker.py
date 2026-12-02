"""Train or run an offline candidate-route ranker using historical links as weak labels.

The output is a priority list for inspection. It does not authorize workflow merging.
The loss follows Burges et al. (ICML 2005), doi:10.1145/1102351.1102363.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import exp, fsum, isfinite
from pathlib import Path
from statistics import mean

from workflow_merge import StepSpace, step_text


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parents[1] / "SG-WGRC" / "data"
DEFAULT_MODEL = HERE / "route_ranker_results.json"
FEATURES = ["goal_cosine", "goal_and_steps_cosine", "best_step_cosine"]
PARAMETERS = {"unlinked_per_trial": 5, "epochs": 300, "learning_rate": 0.5, "l2": 0.01}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


class Catalog:
    def __init__(self, path):
        self.sha = file_hash(path)
        routes = read_json(path)["routes"]
        self.sources = {r["id"]: set(r["source_ids"]) for r in routes}
        self.documents = {}
        for route in routes:
            goal = route["name"]
            steps = [step_text(s) for s in route["steps"]]
            self.documents[route["id"]] = (goal, goal + " " + " ".join(steps), steps)
        if not routes or len(routes) != len(self.documents):
            raise ValueError("Use a nonempty route catalog with unique IDs.")
        self.space = StepSpace(doc[1] for doc in self.documents.values())

    def features(self, query):
        if not query.strip():
            raise ValueError("Empty query")
        sim = self.space.sim
        return {rid: (sim(query, goal), sim(query, full),
                      max((sim(query, step) for step in steps), default=0.0))
                for rid, (goal, full, steps) in self.documents.items()}


def dot(weights, row):
    return fsum(w * x for w, x in zip(weights, row))


def ordered(features, weights):
    return sorted(features, key=lambda rid: (-dot(weights, features[rid]), rid))


def train_weights(groups):
    # Equal weight per commission even if fewer than five comparisons survive.
    weights = [0.0] * len(FEATURES)
    for _ in range(PARAMETERS["epochs"]):
        grad = [PARAMETERS["l2"] * w for w in weights]
        for differences in groups:
            for diff in differences:
                factor = 1 / (1 + exp(dot(weights, diff))) / (len(groups) * len(differences))
                for j, x in enumerate(diff):
                    grad[j] -= factor * x
        weights = [w - PARAMETERS["learning_rate"] * g for w, g in zip(weights, grad)]
    return weights


def metrics(ranks):
    if not ranks:
        return {"tasks": 0, "top1": 0, "top5": 0, "mrr": None}
    return {"tasks": len(ranks), "top1": ranks.count(1),
            "top5": sum(r <= 5 for r in ranks), "mrr": round(mean(1/r for r in ranks), 6)}


def fit(data):
    archive = data / "historical-trials"
    catalog = Catalog(archive / "ROUTES.json")
    trials = read_json(archive / "TRIALS.json")["trials"]
    receipt = read_json(archive / "EXPORT_RECEIPT.json")
    trial_component = {t["id"]: t["source_component"] for t in receipt["selected_trial_provenance"]}
    with (data / "evolution/INDEX.jsonl").open(encoding="utf-8-sig") as f:
        sources = {r["source_id"]: r["component_id"] for line in f if line.strip() and (r := json.loads(line))}
    route_components = {rid: {sources[s] for s in ids} for rid, ids in catalog.sources.items()}
    if set(trial_component) != {t["id"] for t in trials} or len(trials) != len(trial_component):
        raise ValueError("Historical receipt and trial IDs differ or contain duplicates.")
    components = sorted(set(trial_component.values()), key=lambda s: sha256(s.encode()).digest())
    fitting = set(components[::3])  # Same component assignment as evaluate_merge.evaluate.
    rows = {"fit": [], "holdout": []}
    prompt_links = defaultdict(set)
    prompt_folds = defaultdict(set)
    for task in trials:
        component = trial_component[task["id"]]
        if sources[task["source_id"]] != component:
            raise ValueError("Inconsistent trial source component")
        target = task["route_id"]
        if component in route_components[target]:
            raise ValueError("Query's component occurs in its linked route.")
        split = "fit" if component in fitting else "holdout"
        prompt_key = " ".join(task["prompt"].split()).casefold()
        prompt_folds[prompt_key].add(split)
        if split == "fit":
            prompt_links[prompt_key].add(target)
        other_routes = {rid for rid, comps in route_components.items() if component in comps}
        rows[split].append((task, prompt_key, other_routes, catalog.features(task["prompt"])))
    if any(len(folds) > 1 for folds in prompt_folds.values()):
        raise ValueError("Same normalized prompt occurs on both sides of split.")

    comparisons = []
    for task, prompt_key, related, feats in rows["fit"]:
        target = feats[task["route_id"]]
        candidates = set(feats) - related - prompt_links[prompt_key]
        hardest = sorted(candidates, key=lambda rid: (-feats[rid][1], rid))[:PARAMETERS["unlinked_per_trial"]]
        if not hardest:
            raise ValueError("No comparison route for training trial " + task["id"])
        comparisons.append([[x-y for x, y in zip(target, feats[rid])] for rid in hardest])
    weights = train_weights(comparisons)
    methods = {"goal": [1, 0, 0], "goal_and_steps": [0, 1, 0], "learned": weights}
    scores, audit, per_trial = {}, {}, []
    for split, records in rows.items():
        ranks = defaultdict(list)
        clean = defaultdict(list)
        source_in_others = 0
        observed_components = set()
        for task, _, related, feats in records:
            target = task["route_id"]
            this_rank = {name: ordered(feats, vector).index(target) + 1 for name, vector in methods.items()}
            for name, rank in this_rank.items():
                ranks[name].append(rank)
                if not related:
                    clean[name].append(rank)
            source_in_others += any(task["source_id"] in catalog.sources[rid] for rid in related)
            observed_components.add(trial_component[task["id"]])
            per_trial.append({"trial": task["id"], "split": split, "linked_route": target,
                              "other_routes_sharing_component": len(related), "ranks": this_rank})
        scores[split] = {name: metrics(ranks[name]) for name in methods}
        scores[split + "_no_shared_catalog_component"] = {name: metrics(clean[name]) for name in methods}
        audit[split] = {"tasks": len(records), "source_components": len(observed_components),
                        "source_in_linked_route": 0, "component_in_linked_route": 0,
                        "source_in_other_route": source_in_others,
                        "component_in_other_route": sum(bool(r[2]) for r in records)}
    return {"schema": "sg-wgrc-route-ranker-v1", "prediction_target": "archived linked route retrieval",
            "catalog_size": len(catalog.documents), "features": FEATURES, "weights": weights,
            "parameters": PARAMETERS, "training_pairs": sum(map(len, comparisons)),
            "sources_sha256": {"ROUTES.json": catalog.sha, "TRIALS.json": file_hash(archive / "TRIALS.json"),
                               "EXPORT_RECEIPT.json": file_hash(archive / "EXPORT_RECEIPT.json"),
                               "evolution/INDEX.jsonl": file_hash(data / "evolution/INDEX.jsonl")},
            "audit": audit, "evaluation": scores, "per_trial": per_trial}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    train = commands.add_parser("train")
    train.add_argument("--data", type=Path, default=DEFAULT_DATA)
    train.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    rank = commands.add_parser("rank")
    rank.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    rank.add_argument("--routes", type=Path, default=DEFAULT_DATA / "historical-trials/ROUTES.json")
    rank.add_argument("--query-file", type=Path, required=True)
    rank.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    if args.action == "train":
        result = fit(args.data)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result["evaluation"], indent=2))
    else:
        catalog, model = Catalog(args.routes), read_json(args.model)
        if model["sources_sha256"]["ROUTES.json"] != catalog.sha or model["features"] != FEATURES:
            parser.error("Model requires the same route catalog and feature schema as training.")
        weights = model["weights"]
        if len(weights) != len(FEATURES) or not all(isfinite(w) for w in weights) or args.top < 1:
            parser.error("Invalid weights or --top.")
        feats = catalog.features(args.query_file.read_text(encoding="utf-8-sig"))
        print(json.dumps([{"id": rid, "score": dot(weights, feats[rid])}
                          for rid in ordered(feats, weights)[:args.top]], indent=2))


if __name__ == "__main__":
    main()
