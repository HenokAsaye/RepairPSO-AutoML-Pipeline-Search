"""External state-of-the-art AutoML baselines under the same wall-clock budget W as every other method.

* SMAC3 (2.4.1): random-forest Bayesian optimisation, the optimiser inside Auto-sklearn. It searches the same
  109-dimensional encoding with the same projection, folds, metric and fitness as Repair-PSO, so the comparison
  isolates the search strategy. SMAC's own model fitting and acquisition time is part of its budget.
* TPOT (1.1.0, graph search space): evolutionary AutoML system with its own, richer operator space; it uses the
  same search data, folds, ROC-AUC objective and per-pipeline time limit, and max_time_mins = W/60.
Both are used only as baselines; Repair-PSO itself uses no AutoML or optimisation library."""
import os, shutil, tempfile, time, logging, warnings, numpy as np
from pipeline import D, project, decode, auc, class_scores, OutOfTime, TAU_MAX
from optimizers import Tracker, N_SWARM
from sklearn.metrics import balanced_accuracy_score, accuracy_score

TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".smac_tmp")

def smac3(P, seed, W):
    from ConfigSpace import ConfigurationSpace, Float
    from smac import HyperparameterOptimizationFacade as HPO, Scenario
    logging.getLogger("smac").setLevel(logging.ERROR)
    ev = Tracker(P, W)                                 # the clock starts before SMAC builds its model and design
    os.makedirs(TMP, exist_ok=True); out = tempfile.mkdtemp(dir=TMP)
    try:
        cs = ConfigurationSpace(seed=int(seed)); cs.add([Float(f"x{d:03d}", (0.0, 1.0)) for d in range(D)])
        left = max(1.0, W - ev.elapsed())
        sc = Scenario(cs, deterministic=True, n_trials=10**6, walltime_limit=left, seed=int(seed),
                      output_directory=out, name="run")
        def target(config, seed: int = 0) -> float:
            x = np.array([config[f"x{d:03d}"] for d in range(D)])
            ev.count(x); x, _ = project(x)
            try: return float(ev.eval(decode(x)))
            except OutOfTime: return 2.0                 # budget spent; SMAC stops at its own wall-clock check
        smac = HPO(sc, target, initial_design=HPO.get_initial_design(sc, n_configs=N_SWARM),
                   intensifier=HPO.get_intensifier(sc, max_config_calls=1), overwrite=True, logging_level=40)
        smac.optimize()
    finally:
        shutil.rmtree(out, ignore_errors=True)
    return ev

class FixedFolds:
    """The same three stratified folds that define L_ML for every other method."""
    def __init__(self, folds): self.folds = folds
    def split(self, X=None, y=None, groups=None): return iter(self.folds)
    def get_n_splits(self, X=None, y=None, groups=None): return len(self.folds)

def tpot(P, seed, W):
    """TPOT occasionally aborts with "No individuals could be evaluated in the initial population" when its first
    population does not finish inside the time limit. Such a run is repeated once with a fresh budget (lenient to TPOT);
    if the repeat also fails, the run counts as having found no pipeline: loss 1.0 (the worst attainable value,
    i.e. a constant predictor) and test metrics of a class-prior dummy classifier."""
    for attempt in range(2):
        try:
            r = _tpot_once(P, seed + 7919*attempt, W); r.update(failed=False, attempts=attempt+1); return r
        except Exception as e:
            err = repr(e)[:300]
    from sklearn.dummy import DummyClassifier
    d = DummyClassifier(strategy="prior").fit(P.Xtr, P.ytr); p = d.predict(P.Xte)
    return dict(best=1.0, traj=[(float(W), 1.0)], n_full=0, n_low=0, test_bacc=float(balanced_accuracy_score(P.yte, p)),
                test_acc=float(accuracy_score(P.yte, p)), test_auc=0.5, cands=0, infeasible=0, trained_infeasible=0,
                t_infeasible=float("nan"), t_train=float("nan"), elapsed=float(W), search_time=float(W),
                failed=True, attempts=2, error=err)

def _tpot_once(P, seed, W):
    """One TPOT run; returns a result dict (TPOT keeps its own pipelines, so it does not use the Tracker)."""
    warnings.filterwarnings("ignore")
    from distributed import Client, LocalCluster
    from tpot import TPOTClassifier
    t0 = time.time()
    cluster = LocalCluster(n_workers=1, threads_per_worker=1, processes=False, dashboard_address=None)
    client = Client(cluster)
    try:
        est = TPOTClassifier(search_space="graph", scorers=["roc_auc_ovr"], scorers_weights=[1], cv=FixedFolds(P.folds),
                             max_time_mins=(W - (time.time()-t0))/60, max_eval_time_mins=TAU_MAX/60, generations=None,
                             population_size=N_SWARM, n_jobs=1, client=client, verbose=0, random_state=int(seed))
        est.fit(P.Xtr, P.ytr)
        el = time.time() - t0
        E = est.evaluated_individuals
        loss = (1.0 - E["roc_auc_score"].astype(float)).to_numpy()            # NaN = invalid or timed out
        done = E["Completed Timestamp"].astype(float).to_numpy() - t0
        traj, best = [], np.inf
        for i in np.argsort(done):
            if np.isfinite(loss[i]) and loss[i] < best: best = loss[i]; traj.append((round(float(done[i]), 3), round(float(best), 6)))
        pipe = est.fitted_pipeline_                                           # refit on all search data by TPOT
        try:
            p = pipe.predict(P.Xte)
            s = pipe.predict_proba(P.Xte) if hasattr(pipe, "predict_proba") else class_scores(pipe, P.Xte)
            tm = (float(balanced_accuracy_score(P.yte, p)), float(accuracy_score(P.yte, p)), float(auc(P.yte, s, np.unique(P.ytr))))
        except Exception:
            tm = (float("nan"),)*3
        n_ok = int(np.isfinite(loss).sum())
        return dict(best=float(np.nanmin(loss)), traj=traj, n_full=int(len(E)), n_low=0, test_bacc=tm[0], test_acc=tm[1],
                    test_auc=tm[2], cands=int(len(E)), infeasible=int(len(E)-n_ok), trained_infeasible=int(len(E)-n_ok),
                    t_infeasible=float("nan"), t_train=float("nan"), elapsed=el, search_time=float(np.nanmax(done)) if len(done) else el)
    finally:
        client.close(); cluster.close()
