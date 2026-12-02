"""Offline alignment and conservative complete-link grouping of recovered traces."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import log, sqrt
import re
import unicodedata


def terms(text):
    text = unicodedata.normalize("NFKC", text).lower()
    out = Counter()
    for span in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", text):
        if ord(span[0]) < 128:
            if span not in {"the","a","to","with","and","of","for","in","or","is","as","on","if"}:
                out[span] += 1
        else:
            for size, weight in [(1, .3), (2, 1), (3, .6)]:
                for k in range(len(span)-size+1):
                    out[span[k:k+size]] += weight
    return out


class StepSpace:
    def __init__(self, documents):
        docs = list(documents)
        df = Counter(t for text in docs for t in terms(text))
        self.idf = {t: 1+log((1+len(docs))/(1+f)) for t,f in df.items()}
        self.unknown_idf = 1+log(1+len(docs))

    @lru_cache(maxsize=6000)
    def vector(self,text):
        v = {t:log(1+c)*self.idf.get(t,self.unknown_idf) for t,c in terms(text).items()}
        norm = sqrt(sum(w*w for w in v.values())) or 1.
        return {t:w/norm for t,w in v.items()}

    def sim(self,a,b):
        x,y=self.vector(a),self.vector(b)
        if len(x)>len(y):
            x,y=y,x
        return min(1.,sum(w*y.get(k,0.) for k,w in x.items()))


def step_text(step):
    return step if isinstance(step,str) else step["operation"]


def monotone(weights):
    """Maximum total score for one-to-one pairs preserving both observed orders."""
    n,m=len(weights),len(weights[0]) if weights else 0
    table=[[0.]*(m+1) for _ in range(n+1)]
    for i in range(1,n+1):
        for j in range(1,m+1):
            table[i][j]=max(table[i-1][j],table[i][j-1],table[i-1][j-1]+weights[i-1][j-1])
    i,j=n,m
    pairs=[]
    while i and j:
        if table[i][j]==table[i-1][j]:
            i-=1
        elif table[i][j]==table[i][j-1]:
            j-=1
        else:
            pairs.append((i-1,j-1))
            i,j=i-1,j-1
    return pairs[::-1]


def unordered(weights):
    """Exact rectangular assignment by shortest augmenting paths (Hungarian method)."""
    if not weights or not weights[0]:
        return []
    if len(weights)>len(weights[0]):
        return sorted((j,i) for i,j in unordered(list(zip(*weights))))
    rows, cols = len(weights), len(weights[0])
    if any(len(row) != cols for row in weights):
        raise ValueError("Expected a rectangular score matrix")
    row_potential = [0.] * (rows + 1)
    col_potential = [0.] * (cols + 1)
    assigned_row = [0] * (cols + 1)
    for row in range(1, rows + 1):
        assigned_row[0] = row
        col = 0
        slack = [float("inf")] * (cols + 1)
        previous = [0] * (cols + 1)
        visited = set()
        while assigned_row[col]:
            visited.add(col)
            current = assigned_row[col]
            for other in range(1, cols + 1):
                if other in visited:
                    continue
                cost = -weights[current-1][other-1] - row_potential[current] - col_potential[other]
                if cost < slack[other]:
                    slack[other], previous[other] = cost, col
            target = min((j for j in range(1, cols+1) if j not in visited), key=slack.__getitem__)
            delta = slack[target]
            for j in range(cols+1):
                if j in visited:
                    row_potential[assigned_row[j]] += delta
                    col_potential[j] -= delta
                else:
                    slack[j] -= delta
            col = target
        while col:
            start = previous[col]
            assigned_row[col] = assigned_row[start]
            col = start
    return sorted((i-1,j-1) for j,i in enumerate(assigned_row[1:],1) if i and weights[i-1][j-1]>0)


def dependencies(steps):
    """Transitive closure using only declared step dependencies."""
    ids = {s.get("id",i):i for i,s in enumerate(steps) if isinstance(s,dict)}
    if len(ids) != sum(isinstance(s,dict) for s in steps):
        raise ValueError("Duplicate step id")
    edges=set()
    for j,s in enumerate(steps):
        if isinstance(s,dict):
            for pre in s.get("depends_on",[]):
                if pre not in ids:
                    raise ValueError("Unknown dependency")
                edges.add((ids[pre],j))
    for k in range(len(steps)):
        edges|={(a,b) for a,v in edges for w,b in edges if v==w==k}
    if any(a==b for a,b in edges):
        raise ValueError("Cyclic dependency")
    return edges


def evidence(step):
    if isinstance(step,str):
        return []
    return step.get("evidence") or step.get("source_evidence") or []


def typed_match(a,b):
    if not isinstance(a,dict) or not isinstance(b,dict):
        return False
    return (bool(a.get("operation_id")) and a["operation_id"]==b.get("operation_id")
            and all(a.get(k) and b.get(k) and set(a[k])==set(b[k]) for k in ("input_types","output_types")))


def basis_checks(left,right):
    """Compare explicitly evidenced, exclusive basis rules in a shared vocabulary."""
    def indexed(trace):
        rules={}
        for r in trace.get("decision_rules",[]):
            if r.get("kind")!="exclusive_basis":
                continue
            slot=r["slot"]
            if slot in rules:
                raise ValueError("Ambiguous decision slot. Separate conditional branches before comparing.")
            rules[slot]=r
        return rules
    a,b=indexed(left),indexed(right)
    conflicts,unknown=[],[]
    for slot in sorted(a.keys()|b.keys()):
        x,y=a.get(slot,{}),b.get(slot,{})
        if not all(r.get("evidence") and r.get("basis") and r.get("scope") for r in (x,y)):
            unknown.append(slot)
        elif x["scope"]!=y["scope"] or not left.get("rule_vocabulary") or left["rule_vocabulary"]!=right.get("rule_vocabulary"):
            unknown.append(slot)
        elif x["basis"]!=y["basis"]:
            conflicts.append({"slot":slot,"scope":x["scope"],"left":x,"right":y})
    return conflicts,unknown


def compare(left,right,space, *, step_floor=.10, goal_floor=.12, coverage_floor=2/3):
    """Classify a pair of recovered task instances. Thresholds are pilot defaults."""
    a,b=left["steps"],right["steps"]
    shared_types=bool(left.get("type_vocabulary")) and left["type_vocabulary"]==right.get("type_vocabulary")
    def step_score(x, y):
        if shared_types and isinstance(x, dict) and isinstance(y, dict):
            if typed_match(x, y):
                return 1.
            if (x.get("operation_id") and y.get("operation_id") and
                    (x.get("required") is False or y.get("required") is False)):
                # Keep distinct optional actions as source-specific branches.
                return 0.
        return space.sim(step_text(x), step_text(y))
    matrix=[[step_score(x,y) for y in b] for x in a]
    weights=[[v if v>=step_floor else 0. for v in row] for row in matrix]
    chain=monotone(weights)
    free=unordered(weights)
    # Equal-weight solutions need no crossing: prefer the observed order.
    if abs(sum(weights[i][j] for i,j in free) - sum(weights[i][j] for i,j in chain)) < 1e-12:
        free=chain
    basis_conflicts,basis_unknown=basis_checks(left,right)
    contracts=[t.get("goal_contract", {}) for t in (left,right)]
    contract_required=any(t.get("require_goal_contract") or t.get("goal_contract") for t in (left,right))
    known_goal=bool(shared_types and all(c.get("evidence") and c.get("purpose_id")
                                        and c.get("deliverable_id") for c in contracts))
    goal_conflicts=[k for k in ("purpose_id","deliverable_id") if known_goal and contracts[0][k]!=contracts[1][k]]
    ea,eb=dependencies(a),dependencies(b)
    bad=[]
    ambiguous_order=[]
    def identified(i,j):
        if step_text(a[i]) == step_text(b[j]):
            return True
        return bool(shared_types and isinstance(a[i],dict) and isinstance(b[j],dict)
                    and a[i].get("operation_id") and a[i]["operation_id"]==b[j].get("operation_id"))
    for i,j in free:
        for k,l in free:
            reverse=((i,k) in ea and ((l,j) in eb or (right.get("trace_order_verified") and j>l))
                     or (j,l) in eb and left.get("trace_order_verified") and i>k)
            if reverse:
                destination=bad if identified(i,j) and identified(k,l) else ambiguous_order
                destination.append((i,k,j,l))
    declared_conflicts=[]
    for i,j in free:
        for field in ("input_types","output_types"):
            x=a[i].get(field,[]) if isinstance(a[i],dict) else []
            y=b[j].get(field,[]) if isinstance(b[j],dict) else []
            if shared_types and identified(i,j) and x and y and set(x).isdisjoint(y):
                declared_conflicts.append((i,j,field))
    # Choose the stronger order-free mapping only when every crossing is known
    # to be allowed by complete dependency declarations on both sides.
    def crosses(x,y):
        return (x[0]-y[0])*(x[1]-y[1])<0
    crossings=[(x,y) for x,y in combinations(free,2) if crosses(x,y)]
    flexible=(bool(crossings) and left.get("dependencies_complete") and right.get("dependencies_complete")
              and not bad and not ambiguous_order)
    if flexible:
        flexible=all(not any((u,v) in e or (v,u) in e for u,v,e in
                     ((x[0],y[0],ea),(x[1],y[1],eb))) for x,y in crossings)
    aligned=free if flexible else chain
    denom=max(1,len(a)+len(b))
    score=lambda pairs:2*sum(weights[i][j] for i,j in pairs)/denom
    coverage=min(len(aligned)/max(1,len(a)),len(aligned)/max(1,len(b)))
    goal=space.sim(left["goal"],right["goal"])
    independent=all(x.get("component_id") for x in (left,right)) and left["component_id"]!=right["component_id"]
    cited=all(evidence(a[i]) and evidence(b[j]) for i,j in aligned)
    proposed=bool((goal>=goal_floor or known_goal and not goal_conflicts)
                  and coverage>=coverage_floor and len(aligned)>=2 and cited and independent)
    verified_types=bool(shared_types and aligned and all(typed_match(a[i],b[j]) for i,j in aligned))
    unmatched_required={}
    for side,steps,positions in (("left",a,{i for i,j in aligned}),("right",b,{j for i,j in aligned})):
        unmatched_required[side]=[i for i,s in enumerate(steps)
                                  if isinstance(s,dict) and s.get("required") and i not in positions]
    if bad or declared_conflicts or basis_conflicts or goal_conflicts:
        decision="separate"
    elif not independent or not a or not b:
        decision="insufficient"
    elif (ambiguous_order or basis_unknown or any(t.get("require_rule_check") and not t.get("rules_checked") for t in (left,right))
          or (contract_required and not known_goal) or any(unmatched_required.values())):
        decision="partial_or_review"
    elif not aligned and goal<goal_floor:
        decision="insufficient"
    elif proposed and verified_types:
        decision="merge"
    else:
        decision="partial_or_review"
    return {"decision":decision,"goal_score":goal,"ordered_score":score(chain),"unordered_score":score(free),
            "step_coverage":coverage,"dependency_conflicts":bad,"type_conflicts":declared_conflicts,
            "basis_conflicts":basis_conflicts,"basis_unknown":basis_unknown,"unordered_skipped":False,
            "goal_contract_confirmed":known_goal and not goal_conflicts,"goal_conflicts":goal_conflicts,
            "missing_goal_contract":bool(contract_required and not known_goal),"uncertain_order":ambiguous_order,
            "rules_unchecked":[side for side,t in (("left",left),("right",right))
                               if t.get("require_rule_check") and not t.get("rules_checked")],
            "unmatched_required":unmatched_required,
            "candidate_by_similarity":proposed,"typed_pairs_confirmed":verified_types,
            "pairs":[{"left":i,"right":j,"score":matrix[i][j],"left_evidence":evidence(a[i]),
                      "right_evidence":evidence(b[j])} for i,j in aligned],
            "left_only":[i for i in range(len(a)) if i not in {i for i,j in aligned}],
            "right_only":[j for j in range(len(b)) if j not in {j for i,j in aligned}]}


def project_group(traces, block, comparisons):
    """Project witnessed dependencies onto representative slots and topologically order them."""
    def pair(i,j):
        return comparisons[tuple(sorted((i,j)))]
    pivot = min(block, key=lambda i: (-sum(pair(i,j)["ordered_score"] for j in block if j != i), i))
    count = len(traces[pivot]["steps"])
    positions = {pivot: {j:j for j in range(count)}}
    for i in block:
        if i != pivot:
            positions[i] = {(h["right"] if pivot < i else h["left"]):
                            (h["left"] if pivot < i else h["right"]) for h in pair(pivot,i)["pairs"]}
    for i,j in combinations(sorted(block),2):
        for hit in pair(i,j)["pairs"]:
            a = positions[i].get(hit["left"])
            b = positions[j].get(hit["right"])
            if a is not None and b is not None and a != b:
                return pivot, positions, [], "inconsistent_step_correspondence"
    required_before = [set() for _ in range(count)]
    for i, mapping in positions.items():
        for a,b in dependencies(traces[i]["steps"]):
            if a in mapping and b in mapping:
                required_before[mapping[b]].add(mapping[a])
    pending = set(range(count))
    order = []
    while pending:
        next_slot = min((j for j in pending if required_before[j].isdisjoint(pending)), default=None)
        if next_slot is None:
            return pivot, positions, [], "incompatible_combined_dependencies"
        order.append(next_slot)
        pending.remove(next_slot)
    return pivot, positions, order, None


def group(traces,space, *, group_conflicts=None):
    """All cross-group pairs and the combined step precedence must be compatible."""
    comparisons={(i,j):compare(x,traces[j],space) for i,x in enumerate(traces) for j in range(i+1,len(traces))}
    blocks=[(i,) for i in range(len(traces))]
    rejected = set()
    while True:
        choices=[]
        for i,j in combinations(range(len(blocks)),2):
            pairs=[comparisons[tuple(sorted((u,v)))] for u in blocks[i] for v in blocks[j]]
            if all(p["decision"]=="merge" for p in pairs):
                choices.append((min(p["ordered_score"] for p in pairs),i,j))
        for _,i,j in sorted(choices, key=lambda v:(-v[0],v[1],v[2])):
            proposed = tuple(sorted(blocks[i]+blocks[j]))
            if proposed in rejected:
                continue
            conflict = project_group(traces,proposed,comparisons)[3]
            if not conflict:
                blocks[i] = proposed
                blocks.pop(j)
                break
            rejected.add(proposed)
            if group_conflicts is not None:
                group_conflicts.append((proposed, conflict))
        else:
            break
    return blocks,comparisons


def compile_group(traces,block,comparisons):
    """Construct step slots around the observed medoid; retain single-source steps."""
    if not block:
        raise ValueError("Empty group")
    def pair(i,j):
        return comparisons[tuple(sorted((i,j)))]
    if any(pair(i,j)["decision"]!="merge" for i,j in combinations(block,2)):
        raise ValueError("Group contains an unapproved pair")
    pivot, positions, order, conflict = project_group(traces, block, comparisons)
    if conflict:
        raise ValueError("No compatible group workflow: " + conflict)
    def occurrence(i,j):
        return {"source":traces[i]["source_id"],"step_index":j,"step":traces[i]["steps"][j]}
    rows=[[occurrence(pivot,j)] for j in range(len(traces[pivot]["steps"]))]
    extra=[]
    for i in block:
        if i==pivot:
            continue
        mapped=positions[i]
        for idx,pos in mapped.items():
            rows[pos].append(occurrence(i,idx))
        extra.extend(occurrence(i,j) for j in range(len(traces[i]["steps"])) if j not in mapped)
    return {"pivot_source":traces[pivot]["source_id"],
            "steps":[{"observed_in_all":len(rows[j])==len(block),"support":rows[j]} for j in order],
            "unmatched_occurrences":extra,
            "dependencies_by_source":{traces[i]["source_id"]:sorted(dependencies(traces[i]["steps"])) for i in block}}
