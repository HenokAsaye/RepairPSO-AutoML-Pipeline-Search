"""Confirmatory and constraint experiments of the journal version (Sections 4.1-4.5 of the paper).
Fresh seeds, datasets as the unit of analysis. Every run appends one JSON line to journal_results/<study>.jsonl;
the runner is resumable and shuffles its jobs (fixed seed) so that every method sees the same mix of load.

Studies
  main   21 OpenML-CC18 datasets x 15 methods x 4 seeds, wall-clock budget W = 60 s
  w300   21 datasets x 6 methods x 1 seed, W = 300 s
  w900   6 datasets x 4 methods x 1 seed, W = 900 s
  cons   constraint study: 10 datasets x 4 constraint-handling variants x 3 settings x 6 seeds
         B200   budget of 200 candidate proposals, resource limit kappa_max = 10
         B200T  budget of 200 candidate proposals, tight resource limit kappa_max = KAPPA_TIGHT
         W60T   wall-clock budget of 60 s, tight resource limit
Usage:  python run_journal.py --study main --jobs 6
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
import argparse, json, random, subprocess, sys, time, numpy as np
from multiprocessing import Pool
import pipeline as pl
from data import load, ALL_IDS
from optimizers import random_search, tpe, ga, repair_pso, de_rand, cmaes

HERE = os.path.dirname(os.path.abspath(__file__))
EXT_PY = os.path.join(HERE, ".venv_ext", "bin", "python")     # FLAML, AutoGluon and NiaAML live in their own environment
BASE_SEED = 20261226                                          # fresh seeds: different from the first experiment
KAPPA_TIGHT = 6.0
DATASETS = list(ALL_IDS)
SMALL10 = ["climate", "wdbc", "ilpd", "credit_approval", "blood_transfusion", "diabetes", "vehicle", "credit_g", "qsar_biodeg", "banknote"]
W900_DS = ["credit_g", "qsar_biodeg", "spambase", "phoneme", "phishing", "adult"]
EXT = ("FLAML", "AG", "NIAAML")
METHODS = ["RPSO", "RPSO_SH", "RPSO_RCV", "DP", "HR", "SP", "RS", "TPE", "GA", "DE", "CMAES", "SMAC", "SMAC_N", "TPOT", *EXT]
STUDIES = {
    "main": dict(settings={"W60": (60.0, None, 10.0)}, datasets=DATASETS, seeds=range(4),
                 methods=["RPSO", "RPSO_SH", "RPSO_RCV", "DP", "RS", "TPE", "GA", "DE", "CMAES", "SMAC", "SMAC_N", "TPOT", "FLAML", "AG", "NIAAML"]),
    "w300": dict(settings={"W300": (300.0, None, 10.0)}, datasets=DATASETS, seeds=range(1),
                 methods=["RPSO", "GA", "SMAC_N", "TPOT", "FLAML", "AG"]),
    "w900": dict(settings={"W900": (900.0, None, 10.0)}, datasets=W900_DS, seeds=range(1),
                 methods=["RPSO", "SMAC_N", "FLAML", "AG"]),
    "cons": dict(settings={"B200": (600.0, 200, 10.0), "B200T": (600.0, 200, KAPPA_TIGHT), "W60T": (60.0, None, KAPPA_TIGHT)},
                 datasets=SMALL10, seeds=range(6), methods=["RPSO", "HR", "DP", "SP"]),
}

def stream(study, setting, ds, m, seed):
    k = list(STUDIES).index(study)*10 + list(STUDIES[study]["settings"]).index(setting)
    return np.random.default_rng(np.random.SeedSequence([BASE_SEED, seed, DATASETS.index(ds), METHODS.index(m), k]))

def summary(P, ev):
    el = ev.elapsed(); P.deadline = np.inf
    ba, acc, au = P.test_metrics(ev.bcfg) if ev.bcfg is not None else (float("nan"),)*3
    c = ev.bcfg or {"nodes": {}, "edges": (), "est": -1}
    return dict(best=float(ev.best), traj=ev.traj, n_full=ev.n_full, n_low=ev.n_low, n_calls=ev.n_calls, test_bacc=ba,
                test_acc=acc, test_auc=au, cands=ev.cands, infeasible=ev.infeasible, trained_infeasible=ev.trained_infeasible,
                t_infeasible=ev.t_infeasible, t_train=ev.t_train, elapsed=el,
                pipe=dict(nodes=len(c["nodes"]), edges=len(c["edges"]), est=int(c["est"])))

def run_one(probs, study, setting, ds, m, seed):
    W, max_cands, kmax = STUDIES[study]["settings"][setting]
    pl.KAPPA_MAX = kmax                                       # resource limit of this setting (read at call time)
    rng = stream(study, setting, ds, m, seed); s = int(rng.integers(2**31 - 1))
    if m in EXT:
        cmd = [EXT_PY, os.path.join(HERE, "ext_baselines.py"), m, ds, str(s), str(W)]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=3*W + 600, cwd=HERE)
        line = [l for l in p.stdout.splitlines() if l.startswith("{")]
        if not line: raise RuntimeError(f"{m} produced no result: {p.stderr[-300:]}")
        return json.loads(line[-1])
    P = probs(ds, 2 if m == "RPSO_RCV" else 1)
    import sota_baselines as sb
    if m == "TPOT": return sb.tpot(P, s, W, startup_in_budget=False)
    if m == "SMAC": ev = sb.smac3(P, s, W)
    elif m == "SMAC_N": ev = sb.smac3_native(P, s, W)
    elif m == "RS": ev = random_search(P, rng, W)
    elif m == "TPE": ev = tpe(P, rng, W)
    elif m == "GA": ev = ga(P, rng, W)
    elif m == "DE": ev = de_rand(P, rng, W)
    elif m == "CMAES": ev = cmaes(P, rng, W)
    elif m == "RPSO_SH": ev = repair_pso(P, rng, W, sh=True)
    else:                                                     # Repair-PSO (no fidelity rungs) and its constraint variants
        handling = {"RPSO": "project", "RPSO_RCV": "project", "HR": "heuristic", "DP": "death", "SP": "soft"}[m]
        ev = repair_pso(P, rng, W, handling=handling, sh=False, max_cands=max_cands)
    return summary(P, ev)

_PROBS = {}
def probs(ds, repeats):
    if (ds, repeats) not in _PROBS: _PROBS[(ds, repeats)] = load(ds, repeats)[0]
    return _PROBS[(ds, repeats)]

def _work(job):
    study, setting, ds, m, seed = job
    t = time.time()
    try: r = run_one(probs, study, setting, ds, m, seed)
    except Exception as e:
        return dict(study=study, setting=setting, ds=ds, m=m, seed=seed, error=repr(e)[:300])
    r.update(study=study, setting=setting, ds=ds, m=m, seed=seed, wall=time.time() - t); return r

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", required=True, choices=list(STUDIES))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--methods", nargs="+"); ap.add_argument("--datasets", nargs="+"); ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--out")
    a = ap.parse_args(); S = STUDIES[a.study]
    out = a.out or os.path.join(HERE, "journal_results", f"{a.study}.jsonl"); os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        for l in open(out): r = json.loads(l); done.add((r["setting"], r["ds"], r["m"], r["seed"]))
    todo = [(a.study, st, d, m, s) for st in S["settings"] for s in (a.seeds or S["seeds"]) for d in (a.datasets or S["datasets"])
            for m in (a.methods or S["methods"]) if (st, d, m, s) not in done]
    random.Random(7).shuffle(todo)
    print(f"{a.study}: {len(done)} runs already in {out}; {len(todo)} to go, {a.jobs} in parallel", flush=True)
    n = 0; t0 = time.time()
    with Pool(a.jobs, maxtasksperchild=60) as pool:
        for r in pool.imap_unordered(_work, todo):
            if "error" in r and "best" not in r:
                print(f"  {r['setting']} {r['ds']} {r['m']} seed {r['seed']} failed ({r['error']})", flush=True); continue
            with open(out, "a") as f: f.write(json.dumps(r) + "\n")
            n += 1
            if n % 25 == 0 or n == len(todo): print(f"  {n}/{len(todo)} done, {(time.time()-t0)/60:.1f} min", flush=True)
    print("ALL DONE", a.study, n, flush=True)
