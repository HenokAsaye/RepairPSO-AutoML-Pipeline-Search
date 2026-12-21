"""Runs every (dataset, method, seed) combination once and appends one JSON line per run to results.jsonl.
Resumable: runs already in results.jsonl are skipped.

Usage:  python run.py                                  # all runs, one process
        python run.py --jobs 8 --methods RS TPE GA PSO V1 V2 V3 V4
        python run.py --jobs 6 --methods TPOT          # TPOT baseline (slow: ~8 min per run)
        python run.py --limit 600                      # stop starting new runs after 600 s (rerun to continue)
"""
import argparse, json, os, time, numpy as np
from multiprocessing import Pool
from data import load, OPENML_IDS
from optimizers import *
N, T = 10, 9; B = N*(T+1)               # 100 evaluations per run
METHODS = ["RS","TPE","GA","PSO","V1","V2","V3","V4","TPOT"]
DATASETS = list(OPENML_IDS); SEEDS = list(range(30)); OUT = "results.jsonl"
BASE_SEED = 20261205

def stream(ds, m, seed):
    """Independent random stream per run: every (dataset, method, seed) gets its own SeedSequence, so
    different methods never share random samples (e.g. the same initial candidates) for the same seed."""
    return np.random.default_rng(np.random.SeedSequence([BASE_SEED, seed, DATASETS.index(ds), METHODS.index(m)]))

def run_one(P, ds, m, seed):
    rng = stream(ds, m, seed); P.n_eval = 0
    t0 = time.time()
    if m == "RS": ev = random_search(P, rng, B)
    elif m == "TPE": ev = tpe(P, rng, B)
    elif m == "GA": ev = ga(P, rng, N, T)
    elif m == "PSO": ev = repair_pso(P, rng, N, T)
    elif m == "V1": ev = repair_pso(P, rng, N, T, dyn_inertia=False)
    elif m == "V2": ev = repair_pso(P, rng, N, T, boundary=False)
    elif m == "V3": ev = repair_pso(P, rng, N, T, structural=False)
    elif m == "V4": ev = repair_pso(P, rng, N, T, mutation=False)
    elif m == "TPOT":
        from tpot_baseline import run_tpot
        return run_tpot(P, seed=rng.integers(2**31-1), budget=B)
    el = time.time()-t0
    ba, auc = P.test_metrics(ev.bx)
    return dict(best=ev.best, hist=[round(h, 6) for h in ev.hist], n_eval=ev.n, test_bacc=ba, test_auc=auc,
                repairs=ev.repairs, acct_eval_time=ev.acct, elapsed=el)

_PROBS = {}
def _work(job):
    ds, m, seed = job
    if ds not in _PROBS: _PROBS[ds] = load(ds)[0]
    r = run_one(_PROBS[ds], ds, m, seed); r.update(ds=ds, m=m, seed=seed); return r

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1, help="runs executed in parallel (default 1)")
    ap.add_argument("--limit", type=float, default=float("inf"), help="stop starting new runs after this many seconds")
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS, help="methods to run (default: all)")
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS, help="datasets to run (default: all)")
    a = ap.parse_args(); t_start = time.time()
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT): r = json.loads(l); done.add((r["ds"], r["m"], r["seed"]))
    todo = [(d, m, s) for s in SEEDS for d in a.datasets for m in a.methods if (d, m, s) not in done]
    print(f"{len(done)} runs already in {OUT}; {len(todo)} to go, {a.jobs} in parallel", flush=True)
    n = 0
    with Pool(a.jobs) as pool:
        for r in pool.imap_unordered(_work, todo):
            with open(OUT, "a") as f: f.write(json.dumps(r)+"\n")
            n += 1
            if n % 20 == 0 or n == len(todo): print(f"  {n}/{len(todo)} runs done", flush=True)
            if time.time()-t_start > a.limit:
                pool.terminate(); print("time limit reached; new runs:", n, "- run again to continue"); raise SystemExit(0)
    print("ALL DONE; new runs:", n)
