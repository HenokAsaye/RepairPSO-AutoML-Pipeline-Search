"""Shows experiment progress: runs finished per dataset and method, plus the latest runs.
Usage: python progress.py            (or: watch -n 30 .venv/bin/python progress.py)"""
import json, collections, os
from run import METHODS, DATASETS, SEEDS
R = [json.loads(l) for l in open("results.jsonl")] if os.path.exists("results.jsonl") else []
c = collections.Counter((r["ds"], r["m"]) for r in R)
print(f"{'dataset':18s}" + "".join(f"{m:>7s}" for m in METHODS))
for d in DATASETS:
    print(f"{d:18s}" + "".join(f"{c[(d, m)]:>7d}" for m in METHODS))
print(f"\ntotal {len(R)} / {len(METHODS)*len(DATASETS)*len(SEEDS)} runs ({len(SEEDS)} per cell)\n\nlatest runs:")
for r in R[-5:]:
    print(f"  {r['ds']:18s} {r['m']:6s} seed {r['seed']:2d}  best f {r['best']:.4f}  test AUC {r['test_auc']:.4f}  {r['wall']:6.1f}s")
