"""Shows experiment progress: runs finished per dataset and method, plus the latest runs.
Usage: python progress.py            (or: watch -n 10 .venv/bin/python progress.py)"""
import json, collections, os
R = [json.loads(l) for l in open("results.jsonl")] if os.path.exists("results.jsonl") else []
c = collections.Counter((r["ds"], r["m"]) for r in R)
ms = ["RS", "TPE", "GA", "PSO", "V1", "V2", "V3", "V4", "TPOT"]
print(f"{'dataset':18s}" + "".join(f"{m:>6s}" for m in ms))
for d in ["blood_transfusion", "credit_g", "vehicle"]:
    print(f"{d:18s}" + "".join(f"{c[(d, m)]:>6d}" for m in ms))
print(f"\ntotal {len(R)} / 810 runs (30 per cell)\n\nlatest runs:")
for r in R[-5:]:
    print(f"  {r['ds']:18s} {r['m']:5s} seed {r['seed']:2d}  best f {r['best']:.4f}  test AUC {r['test_auc']:.4f}  {r['elapsed']:6.1f}s")
