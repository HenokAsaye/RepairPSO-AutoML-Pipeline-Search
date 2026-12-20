"""Phase-2 experiment: every (dataset, method, seed) run gets the same wall-clock budget W and appends one JSON
line to results.jsonl. Resumable: runs already in results.jsonl are skipped. Jobs are shuffled (fixed seed) so
that every method sees the same mix of parallel load on the machine.

Usage:  python run.py --jobs 6                         # all runs
        python run.py --jobs 6 --methods RPSO SMAC     # a subset
        python run.py --seeds 0 1 --W 20 --out pilot.jsonl   # quick pilot
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")   # one thread per run
import argparse, json, random, time, numpy as np
from multiprocessing import Pool
from data import load, OPENML_IDS
from optimizers import random_search, tpe, ga, repair_pso

W_DEFAULT = 60.0                         # wall-clock budget per run, seconds
MAIN = ["RS", "TPE", "GA", "SMAC", "TPOT", "RPSO"]
ABL = ["NOPROJ", "NOVS", "NOSH", "P1", "DP", "SP", "DE"]
METHODS = MAIN + ABL
DATASETS = list(OPENML_IDS); SEEDS = list(range(30)); OUT = "results.jsonl"
BASE_SEED = 20261218

def stream(ds, m, seed):
    """Independent random stream per run: (dataset, method, seed) -> own SeedSequence, so different methods
    never share random samples for the same seed, and every run is reproducible."""
    return np.random.default_rng(np.random.SeedSequence([BASE_SEED, seed, DATASETS.index(ds), METHODS.index(m)]))

def run_one(P, ds, m, seed, W):
    rng = stream(ds, m, seed)
    if m in ("SMAC", "TPOT"):
        import sota_baselines as sb
        s = int(rng.integers(2**31 - 1))
        if m == "TPOT": return sb.tpot(P, s, W)
        ev = sb.smac3(P, s, W)
    elif m == "RS": ev = random_search(P, rng, W)
    elif m == "TPE": ev = tpe(P, rng, W)
    elif m == "GA": ev = ga(P, rng, W)
    elif m == "RPSO": ev = repair_pso(P, rng, W)
    elif m == "NOPROJ": ev = repair_pso(P, rng, W, handling="heuristic")
    elif m == "NOVS": ev = repair_pso(P, rng, W, vsync=False)
    elif m == "NOSH": ev = repair_pso(P, rng, W, sh=False)
    elif m == "P1": ev = repair_pso(P, rng, W, handling="heuristic", vsync=False, sh=False)
    elif m == "DP": ev = repair_pso(P, rng, W, handling="death")
    elif m == "SP": ev = repair_pso(P, rng, W, handling="soft")
    elif m == "DE": ev = repair_pso(P, rng, W, de=True)
    el = ev.elapsed()
    P.deadline = np.inf
    ba, acc, au = P.test_metrics(ev.bcfg) if ev.bcfg is not None else (float("nan"),)*3
    c = ev.bcfg or {"nodes": {}, "edges": (), "est": -1}
    return dict(best=float(ev.best), traj=ev.traj, n_full=ev.n_full, n_low=ev.n_low, n_calls=ev.n_calls, test_bacc=ba, test_acc=acc, test_auc=au,
                cands=ev.cands, infeasible=ev.infeasible, trained_infeasible=ev.trained_infeasible,
                t_infeasible=ev.t_infeasible, t_train=ev.t_train, elapsed=el, search_time=el,
                pipe=dict(nodes=len(c["nodes"]), edges=len(c["edges"]), est=int(c["est"])))

_PROBS = {}
def _work(job):
    ds, m, seed, W = job
    if ds not in _PROBS: _PROBS[ds] = load(ds)[0]
    t = time.time()
    try: r = run_one(_PROBS[ds], ds, m, seed, W)
    except Exception as e:                       # never let one run stop the experiment; it is retried on resume
        return dict(ds=ds, m=m, seed=seed, error=repr(e)[:300])
    r.update(ds=ds, m=m, seed=seed, W=W, wall=time.time()-t); return r

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--W", type=float, default=W_DEFAULT, help="wall-clock budget per run in seconds")
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out): r = json.loads(l); done.add((r["ds"], r["m"], r["seed"]))
    todo = [(d, m, s, a.W) for s in a.seeds for d in a.datasets for m in a.methods if (d, m, s) not in done]
    random.Random(7).shuffle(todo)
    print(f"{len(done)} runs already in {a.out}; {len(todo)} to go, {a.jobs} in parallel, W = {a.W:.0f} s", flush=True)
    n = 0; t0 = time.time()
    with Pool(a.jobs, maxtasksperchild=20) as pool:
        for r in pool.imap_unordered(_work, todo):
            if "error" in r and "best" not in r:
                print(f"  run {r['ds']} {r['m']} seed {r['seed']} failed ({r['error']}); skipped, rerun to retry", flush=True)
                continue
            with open(a.out, "a") as f: f.write(json.dumps(r) + "\n")
            n += 1
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} runs done, {(time.time()-t0)/60:.1f} min", flush=True)
    print("ALL DONE; new runs:", n)
