"""Shortlist recovered instances, verify candidate pairs and compile evidence-compatible groups."""
import argparse
from collections import Counter, defaultdict
from heapq import nlargest
import json
from math import ceil, log, sqrt
from pathlib import Path
import re
import sys
import unicodedata

PROTOTYPE = Path(__file__).resolve().parents[2] / "原型"
sys.path.insert(0, str(PROTOTYPE))
from group_workflows import grounded_trace, unique_index
from workflow_merge import StepSpace, compare, compile_group, project_group, step_text


def features(text):
    """Chinese adjacent bigrams and trigrams, ASCII words; ignore numbers and identifiers."""
    result = Counter()
    for part in re.findall(r"[\u3400-\u9fff]+|[a-z][a-z0-9_]*", unicodedata.normalize("NFKC", text).lower()):
        if part.isascii():
            if len(part) >= 2 and not re.fullmatch(r"[0-9a-f]{8,}|conv_[0-9a-f]+", part):
                result[part] += 1
        else:
            for size in (2, 3):
                result.update(part[i:i + size] for i in range(len(part) - size + 1))
    return result


def ranked_channel(documents, components, k):
    """Exact positive cosine neighbors for a pruned, L2-normalized TF-IDF representation."""
    n = len(documents)
    df = Counter()
    for doc in documents:
        df.update(features(doc).keys())
    df_limit = min(96, max(8, ceil(n * 0.4)))
    weights = {t: 1 + log((n + 1) / (f + 1)) for t, f in df.items() if 2 <= f <= df_limit}
    postings = defaultdict(list)
    vectors = []
    for i, doc in enumerate(documents):
        ranked = nlargest(96, (((1 + log(c)) * weights[t], t)
                               for t, c in features(doc).items() if t in weights))
        norm = sqrt(sum(w * w for w, t in ranked)) or 1.
        vector = [(t, w / norm) for w, t in ranked]
        for t, w in vector:
            postings[t].append((i, w))
        vectors.append(vector)
    neighbors = []
    visited = 0
    for i, vector in enumerate(vectors):
        scores = defaultdict(float)
        for t, weight in vector:
            for j, other in postings[t]:
                if j != i and components[j] and components[i] and components[j] != components[i]:
                    scores[j] += weight * other
        visited += len(scores)
        neighbors.append(nlargest(k, scores, key=lambda j: (scores[j], -j)))
    return neighbors, {"document_count": n, "nonempty_vectors": sum(map(bool, vectors)),
                       "indexed_features": len(postings), "max_document_frequency": df_limit,
                       "max_features_per_document": 96, "positive_directed_dot_products": visited}


def neighbor_edges(neighbors, k):
    return {tuple(sorted((i, j))) for i, row in enumerate(neighbors) for j in row[:k]}


def latent_channel(documents, components, k):
    """Unsupervised latent semantic index on corpus terms, with blockwise neighbor selection."""
    import numpy as np

    counts = [features(d) for d in documents]
    n = len(counts)
    df = Counter(t for bag in counts for t in bag)
    vocab = sorted((t for t, f in df.items() if 2 <= f <= 0.8*n), key=lambda t: (-df[t], t))[:4096]
    dimension = min(64, n-1, len(vocab)-1)
    if dimension < 2:
        return [[] for _ in documents], {"latent_dimensions": 0, "vocabulary": len(vocab)}
    index = {t:j for j,t in enumerate(vocab)}
    weights = [(1 + log((n+1)/(1+df[t]))) for t in vocab]
    vectors = np.zeros((n,len(vocab)), dtype=np.float32)
    for i, bag in enumerate(counts):
        for term, count in bag.items():
            j = index.get(term)
            if j is not None:
                vectors[i,j] = (1 + log(count)) * weights[j]
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    width = min(dimension+12, n, len(vocab))
    rng = np.random.default_rng(731)
    probe = rng.standard_normal((len(vocab),width),dtype=np.float32)
    basis = np.linalg.qr(vectors @ probe, mode="reduced")[0]
    basis = np.linalg.qr(vectors @ (vectors.T @ basis), mode="reduced")[0]
    reduced = basis.T @ vectors
    values, axes = np.linalg.eigh(reduced @ reduced.T)
    keep = np.flatnonzero(values > max(float(values[-1])*1e-7, 1e-9))[-dimension:]
    projected = (basis @ axes[:,keep]) * np.sqrt(values[keep])
    projected /= np.maximum(np.linalg.norm(projected, axis=1, keepdims=True), 1e-12)
    component_ids = np.asarray([c or "" for c in components])
    neighbors = []
    for start in range(0, n, 96):
        sim = projected[start:start+96] @ projected.T
        for offset,scores in enumerate(sim):
            c = component_ids[start+offset]
            eligible = np.flatnonzero((component_ids != c) & (component_ids != "") & (scores > 1e-8)) if c else []
            if len(eligible):
                order = np.lexsort((eligible,-scores[eligible]))
                neighbors.append(eligible[order[:k]].tolist())
            else:
                neighbors.append([])
    return neighbors, {"latent_dimensions":len(keep), "vocabulary":len(vocab), "seed":731,
                       "numpy":np.__version__, "oversampling":12, "power_iterations":1}


def fuse_rankings(lexical, latent, k):
    width = 4*k
    combined = []
    for words, concepts in zip(lexical, latent):
        scores = Counter()
        for ranking in (words, concepts):
            for rank, j in enumerate(ranking[:width], 1):
                scores[j] += 1/(20+rank)
        combined.append(nlargest(k,scores,key=lambda j:(scores[j],-j)))
    return combined


def expand_candidates(base, rankings, extra):
    """Keep every baseline edge. Select supplementary pairs by symmetric rank fusion."""
    priorities = Counter()
    for model_rows in rankings:
        for i,row in enumerate(model_rows):
            for rank,j in enumerate(row,1):
                pair = (i,j) if i<j else (j,i)
                if pair not in base:
                    priorities[pair] += 1/(20+rank)
    chosen = nlargest(extra, priorities, key=lambda p:(priorities[p], -p[0], -p[1]))
    return base.union(chosen)


def shortlist(channels, components, k=16, *, strategy="auto"):
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if strategy not in ("auto", "lexical", "expanded"):
        raise ValueError("Expected auto, lexical or expanded strategy")
    channels = tuple(channels)
    edges, audit, rankings = set(), [], []
    requested = strategy == "expanded" or (strategy == "auto" and len(channels) >= 2)
    use_expansion = requested and len(components) >= 32
    for documents in channels:
        if len(documents) != len(components):
            raise ValueError("Every channel must contain one document per instance")
        neighbors, stats = ranked_channel(documents, components, 4*k if use_expansion else k)
        edges.update(neighbor_edges(neighbors, k))
        rankings.append(neighbors)
        if use_expansion:
            try:
                latent, info = latent_channel(documents, components, 4*k)
            except ModuleNotFoundError as exc:
                if exc.name != "numpy":
                    raise
                use_expansion = False
                info = {"latent_unavailable":"numpy"}
            else:
                rankings.append(latent)
            stats.update(info)
        audit.append(stats)
    count = len(edges)
    if use_expansion:
        edges = expand_candidates(edges,rankings,count//4)
    return edges, {"k_per_channel":k, "channels":audit, "strategy":"expanded" if use_expansion else "lexical",
                   "base_candidate_pairs":count, "extra_candidate_pairs":len(edges)-count,
                   "unique_candidate_pairs":len(edges)}


def group_recovered(payload, sessions, annotations=None, *, k=16):
    """Accept the native group-stage contract. Unexamined pairs never license a merge."""
    sources = unique_index(sessions, "session")
    instances = unique_index(payload["instances"], "instance")
    annotations = {} if annotations is None else annotations
    if annotations.keys() - instances.keys():
        raise ValueError("Unknown annotated instance")
    keys, traces = list(instances), []
    for key, item in instances.items():
        if key in annotations and "merge_annotation" in item:
            raise ValueError(f"Duplicate annotation: {key}")
        traces.append(grounded_trace(item, sources[item["session_id"]],
                                     annotations.get(key, item.get("merge_annotation"))))
    goals = [row["goal"] for row in traces]
    steps = [[step_text(s) for s in row["steps"]] for row in traces]
    edges, stats = shortlist([goals, [" ".join(s) for s in steps]], [r["component_id"] for r in traces], k)
    space = StepSpace(goals + [s for sequence in steps for s in sequence])
    comparisons = {pair: compare(traces[pair[0]], traces[pair[1]], space) for pair in sorted(edges)}
    # Deterministic strongest-edge-first agglomeration. All cross-block pairs
    # must already have a positive verdict; a missing shortlisted pair is unknown.
    blocks = {i: (i,) for i in range(len(traces))}
    owner = list(range(len(traces)))
    positive = {p for p, v in comparisons.items() if v["decision"] == "merge"}
    conflicts = []
    for i, j in sorted(positive, key=lambda p: (-comparisons[p]["ordered_score"], p)):
        a, b = sorted((owner[i], owner[j]))
        if a == b or any(tuple(sorted((u, v))) not in positive for u in blocks[a] for v in blocks[b]):
            continue
        joined = tuple(sorted(blocks[a] + blocks[b]))
        conflict = project_group(traces, joined, comparisons)[3]
        if conflict:
            conflicts.append({"members": [keys[u] for u in joined], "reason": conflict})
            continue
        for u in blocks.pop(b):
            owner[u] = a
        blocks[a] = joined
    stats.update(all_possible_pairs=len(traces) * (len(traces) - 1) // 2,
                 positive_edges=len(positive), pair_decisions=dict(Counter(v["decision"] for v in comparisons.values())))
    return {"retrieval": stats, "group_conflicts": conflicts,
            "groups": [{"members": [keys[u] for u in block]} for block in blocks.values()],
            "pairs": [{"left_instance": keys[i], "right_instance": keys[j], **v}
                      for (i, j), v in comparisons.items()],
            "compiled": [{"members": [keys[u] for u in block], **compile_group(traces, block, comparisons)}
                         for block in blocks.values() if len(block) > 1]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--sessions", type=Path, help="Native evolution sessions JSONL")
    parser.add_argument("--annotations", type=Path, help="Optional grounded annotation mapping")
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_bytes())
    sessions = request.get("sessions", [])
    if args.sessions:
        needed = {x["session_id"] for x in request["instances"]}
        with args.sessions.open(encoding="utf-8-sig") as records:
            sessions = [row for line in records if (row := json.loads(line))["id"] in needed]
    annotations = json.loads(args.annotations.read_bytes()) if args.annotations else request.get("annotations")
    result = group_recovered(request, sessions, annotations, k=args.k)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
