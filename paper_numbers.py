"""Prints the pooled numbers quoted in the text of Section 4 and the abstract that are not in a table:
pooled Wilcoxon tests over all 150 (dataset, seed) pairs, relative differences, evaluation counts,
the time Repair-PSO's mean curve needs to reach each method's final mean, the infeasible share of candidates,
and the measured cost of low-fidelity evaluations.   Usage: python paper_numbers.py"""
import json, numpy as np
from scipy.stats import wilcoxon
from run import MAIN, ABL, DATASETS, SEEDS, W_DEFAULT as W

R = [json.loads(l) for l in open("results.jsonl")]
V = {(r["ds"], r["m"], r["seed"]): r for r in R}
GRID = np.arange(0, W + 1e-9, 0.5)
def final(r): return min(f for t, f in r["traj"] if t <= W)
def val(r, key): return final(r) if key == "final" else r[key]
def vec(m, key): return np.array([val(V[(d, m, s)], key) for d in DATASETS for s in SEEDS], float)
def runs(d, m): return [V[(d, m, s)] for s in SEEDS]
def curve(r):
    y = np.full(len(GRID), np.nan); best = np.nan; pts = [(t, f) for t, f in r["traj"] if t <= W]; j = 0
    for gi, g in enumerate(GRID):
        while j < len(pts) and pts[j][0] <= g: best = pts[j][1] if np.isnan(best) else min(best, pts[j][1]); j += 1
        y[gi] = best
    return y
def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for i, k in enumerate(o): run = max(run, min(1, (len(ps) - i)*ps[k])); adj[k] = run
    return adj

print(f"{len(R)} runs")
for key, lower in [("final", True), ("test_auc", False), ("test_acc", False), ("test_bacc", False)]:
    ref = vec("RPSO", key)
    for fam in (MAIN[:-1], ABL):
        ps = [wilcoxon(ref, vec(m, key)).pvalue for m in fam]; ph = holm(np.array(ps))
        for m, p, h in zip(fam, ps, ph):
            b = vec(m, key); wins = np.sum(ref < b) if lower else np.sum(ref > b)
            print(f"{key:9s} RPSO {ref.mean():.4f} vs {m:6s} {b.mean():.4f}  rel {100*(b.mean()-ref.mean())/b.mean():+6.2f}%  "
                  f"pooled p {p:.2e}  Holm {h:.2e}  RPSO better in {wins}/150")
    print()

print("time (s) at which Repair-PSO's mean best-so-far curve reaches each method's final mean (n/r = not within W):")
for d in DATASETS:
    mu = np.nanmean([curve(r) for r in runs(d, "RPSO")], 0); out = []
    for m in ["RS", "TPE", "GA", "SMAC", "TPOT", "DP", "SP"]:
        idx = np.where(mu <= np.mean([final(r) for r in runs(d, m)]))[0]; out.append(f"{m} {GRID[idx[0]] if len(idx) else 'n/r'}")
    print(f"  {d:18s}", " | ".join(out))

print("\nevaluations per run (mean): full-fidelity / low-fidelity")
for d in DATASETS:
    print(f"  {d:18s}", "  ".join(f"{m} {np.mean([r['n_full'] for r in runs(d, m)]):.0f}/{np.mean([r['n_low'] for r in runs(d, m)]):.0f}"
                                   for m in ["RS", "TPE", "GA", "SMAC", "TPOT", "RPSO", "NOSH"]))

print("\nmeasured training cost: full evaluation (from A3, no rungs) and low-fidelity evaluation (from Repair-PSO)")
for d in DATASETS:
    a = np.mean([r["n_full"] for r in runs(d, "RPSO")]); b = np.mean([r["n_low"] for r in runs(d, "RPSO")])
    cf = np.mean([r["t_train"] for r in runs(d, "NOSH")]) / np.mean([r["n_full"] for r in runs(d, "NOSH")])
    cl = (np.mean([r["t_train"] for r in runs(d, "RPSO")]) - a*cf) / b
    print(f"  {d:18s} full {1000*cf:.1f} ms, low {1000*cl:.1f} ms, ratio {cl/cf:.2f}")

tot = lambda m, k: sum(r[k] for r in R if r["m"] == m)
print("\nshare of candidates infeasible before projection (pooled):",
      {m: round(100*tot(m, "infeasible")/tot(m, "cands"), 1) for m in ["RS", "TPE", "GA", "SMAC", "RPSO"]})
print("per dataset, Repair-PSO:", {d: round(100*sum(r["infeasible"] for r in runs(d, "RPSO"))/sum(r["cands"] for r in runs(d, "RPSO")), 1) for d in DATASETS})
print("TPOT runs repeated:", sum(r.get("attempts") == 2 for r in R), " failed:", sum(bool(r.get("failed")) for r in R))
