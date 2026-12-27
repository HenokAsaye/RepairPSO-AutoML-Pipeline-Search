"""Scaling of the minimum-distortion projection with the number of node slots K (Section 4.6 of the paper).
The projection only touches the structural genes (activation of each node, one gene per possible edge), so it can
be timed without training any pipeline. For K in {8, 10, 12, 14, 16}, random infeasible structures are drawn and
projected (i) exactly (branch and bound over node sets + minimum-weight feedback arc set by dynamic programming,
as pipeline.project) and (ii) by a greedy fallback (cheapest node removals per unit of cost, then the
Eades-Lin-Smyth ordering heuristic for the feedback arc set). Reports run time and the distortion of the greedy
result relative to the exact one. At K = 8 the exact routine is checked against pipeline.project.
Usage: python scaling.py  ->  journal_results/scaling.json"""
import json, os, time, numpy as np
import pipeline as pl
from pipeline import KAPPA_PRE, KAPPA_EST, OFF, is_acyclic

KMAX = 10.0                    # resource limit; set to infinity for the acyclicity-only worst case
CAP = 20.0                     # seconds per exact projection before it is recorded as not finished

def dist(v): return (v - OFF)**2

def fas_exact(nodes, w, t_end):
    n = len(nodes)
    if n < 2: return 0.0, set()
    pos = {k: t for t, k in enumerate(nodes)}; W = np.zeros((n, n))
    for (i, j), c in w.items(): W[pos[i], pos[j]] = c
    full = 1 << n; back = np.zeros((n, full))
    for S in range(1, full):
        low = (S & -S).bit_length() - 1; back[:, S] = back[:, S & (S - 1)] + W[:, low]
    f = np.full(full, np.inf); f[0] = 0.0; arg = np.zeros(full, dtype=int)
    for S in range(full):
        if (S & 1023) == 0 and time.time() > t_end: raise TimeoutError
        if not np.isfinite(f[S]): continue
        for v in range(n):
            if S >> v & 1: continue
            T = S | (1 << v); c = f[S] + back[v, S]
            if c < f[T] - 1e-15: f[T] = c; arg[T] = v
    order = []; S = full - 1
    while S: v = arg[S]; order.append(v); S &= ~(1 << v)
    order.reverse(); rank = {nodes[v]: r for r, v in enumerate(order)}
    return float(f[full - 1]), {(i, j) for (i, j) in w if rank[j] < rank[i]}

def fas_greedy(nodes, w):
    """Weighted Eades-Lin-Smyth heuristic: peel sinks to the back and sources to the front, otherwise move the node
    with the largest (outgoing - incoming) weight to the front; remove the edges that point backwards."""
    left = set(nodes); front, back = [], []
    out = lambda v: sum(c for (i, j), c in w.items() if i == v and j in left)
    inn = lambda v: sum(c for (i, j), c in w.items() if j == v and i in left)
    while left:
        moved = True
        while moved:
            moved = False
            for v in sorted(left):
                if not any(i == v and j in left for (i, j) in w): back.insert(0, v); left.discard(v); moved = True
                elif not any(j == v and i in left for (i, j) in w): front.append(v); left.discard(v); moved = True
        if left:
            v = max(sorted(left), key=lambda u: out(u) - inn(u)); front.append(v); left.discard(v)
    rank = {v: r for r, v in enumerate(front + back)}
    rem = {(i, j) for (i, j) in w if rank[j] < rank[i]}
    return sum(w[e] for e in rem), rem

def project_struct(a, ops, ce, E, exact=True, t_end=np.inf):
    """a: {node: activation gene}, ops: {node: operator}, ce: estimator cost, E: {(i, j): edge gene} of the
    active edges. Returns the minimum (exact) or greedy distortion of a feasible repair."""
    A = sorted(a)
    if exact:
        n = len(A); cands = []
        for m in range(1 << n):
            off = [A[t] for t in range(n) if m >> t & 1]
            if ce + sum(KAPPA_PRE[ops[k]] for k in A if k not in off) > KMAX: continue
            cands.append((sum(dist(a[k]) for k in off), len(off), m, off))
        cands.sort(key=lambda c: (c[0], c[1], c[2])); best = np.inf
        for nc, _, _, off in cands:
            if time.time() > t_end: raise TimeoutError
            if nc >= best: break
            keep = [k for k in A if k not in off]; Ek = {e: v for e, v in E.items() if e[0] in keep and e[1] in keep}
            fc = 0.0 if is_acyclic(keep, list(Ek)) else fas_exact(keep, {e: dist(v) for e, v in Ek.items()}, t_end)[0]
            best = min(best, nc + fc)
        return best
    keep = list(A); nc = 0.0
    while ce + sum(KAPPA_PRE[ops[k]] for k in keep) > KMAX:
        k = min(keep, key=lambda u: (dist(a[u])/KAPPA_PRE[ops[u]], u)); keep.remove(k); nc += dist(a[k])
    Ek = {e: v for e, v in E.items() if e[0] in keep and e[1] in keep}
    fc = 0.0 if is_acyclic(keep, list(Ek)) else fas_greedy(keep, {e: dist(v) for e, v in Ek.items()})[0]
    return nc + fc

def sample(K, rng):
    """Random structure as produced by a uniformly drawn position: each node and edge active with probability 1/2."""
    while True:
        act = rng.random(K); ops = rng.integers(0, len(KAPPA_PRE), K); ce = KAPPA_EST[rng.integers(0, len(KAPPA_EST))]
        a = {k: act[k] for k in range(K) if act[k] >= 0.5}
        E = {(i, j): g for i in a for j in a if i != j and (g := rng.random()) >= 0.5}
        feas = ce + sum(KAPPA_PRE[ops[k]] for k in a) <= KMAX and is_acyclic(list(a), list(E))
        if not feas: return a, {k: int(ops[k]) for k in a}, ce, E

def check_against_pipeline(n=200, seed=1):
    """At K = 8 the generic exact routine must give the same distortion as pipeline.project."""
    rng = np.random.default_rng(seed); worst = 0.0
    for _ in range(n):
        x = rng.random(pl.D)
        if pl.is_feasible(x): continue
        xp, _ = pl.project(x); d_pipe = float(np.sum((xp - np.clip(x, 0, 1))**2))
        A = pl.active(x); ops = pl.node_ops(x)
        a = {k: x[pl.aidx(k)] for k in A}; E = {(i, j): x[pl.eidx(i, j)] for (i, j) in pl.active_edges(x, A)}
        d_gen = project_struct(a, {k: int(ops[k]) for k in A}, pl.KAPPA_EST[pl.est_op(x)], E)
        worst = max(worst, abs(d_gen - d_pipe))
    return worst

if __name__ == "__main__":
    res = {"check_K8_max_abs_diff": check_against_pipeline()}
    print("check against pipeline.project at K=8, max |difference| =", res["check_K8_max_abs_diff"], flush=True)
    for budget in (10.0, np.inf):
      KMAX = budget
      for K, n in ((8, 300), (10, 100), (12, 50), (14, 50), (16, 50)):
        rng = np.random.default_rng(100 + K); te, tg, ratio, unfinished = [], [], [], 0
        for _ in range(n):
            a, ops, ce, E = sample(K, rng)
            t = time.perf_counter(); dg = project_struct(a, ops, ce, E, exact=False); tg.append(time.perf_counter() - t)
            t = time.perf_counter()
            try:
                de = project_struct(a, ops, ce, E, exact=True, t_end=time.time() + CAP); te.append(time.perf_counter() - t)
                ratio.append(dg/de if de > 0 else 1.0)
            except TimeoutError:
                unfinished += 1
        res[f"{'budget' if np.isfinite(budget) else 'acyclic_only'}_K{K}"] = dict(n=n,  exact_ms_median=1000*float(np.median(te)) if te else None,
                            exact_ms_p95=1000*float(np.percentile(te, 95)) if te else None,
                            exact_ms_max=1000*float(np.max(te)) if te else None, exact_unfinished=unfinished,
                            greedy_ms_median=1000*float(np.median(tg)), greedy_ms_max=1000*float(np.max(tg)),
                            greedy_over_exact_median=float(np.median(ratio)) if ratio else None,
                            greedy_optimal_share=float(np.mean(np.isclose(ratio, 1.0))) if ratio else None)
        print(budget, K, res[f"{'budget' if np.isfinite(budget) else 'acyclic_only'}_K{K}"], flush=True)
    os.makedirs("journal_results", exist_ok=True)
    json.dump(res, open("journal_results/scaling.json", "w"), indent=1)
