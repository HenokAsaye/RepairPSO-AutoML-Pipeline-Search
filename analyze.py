"""Quick terminal summary of results.jsonl while the experiment is running or after it (no files written).
Shows, per dataset, the mean fitness at the wall-clock budget, test ROC-AUC and accuracy of every method
with at least one finished run, and the two-sided Wilcoxon p-value against Repair-PSO on the seeds both have.
Usage: python analyze.py"""
import json, numpy as np
from scipy.stats import wilcoxon
from run import METHODS, DATASETS, W_DEFAULT
R = [json.loads(l) for l in open("results.jsonl")]
def final(r): c = [f for t, f in r["traj"] if t <= W_DEFAULT]; return min(c) if c else np.nan
for ds in DATASETS:
    by = {m: {r["seed"]: r for r in R if r["ds"] == ds and r["m"] == m} for m in METHODS}
    if not any(by.values()): continue
    print(f"\n== {ds}")
    ref = by["RPSO"]
    for m in METHODS:
        if not by[m]: continue
        f = np.array([final(r) for r in by[m].values()]); auc = np.array([r["test_auc"] for r in by[m].values()])
        acc = np.array([r["test_acc"] for r in by[m].values()]); seeds = sorted(set(by[m]) & set(ref))
        p = ""
        if m != "RPSO" and len(seeds) >= 6:
            a = [final(ref[s]) for s in seeds]; b = [final(by[m][s]) for s in seeds]
            p = f"  p={wilcoxon(a, b).pvalue:.4f} (n={len(seeds)})" if a != b else ""
        print(f"  {m:6s} n={len(f):2d}  f {np.nanmean(f):.4f}+-{np.nanstd(f):.4f}  AUC {np.nanmean(auc):.4f}  acc {np.nanmean(acc):.3f}{p}")
