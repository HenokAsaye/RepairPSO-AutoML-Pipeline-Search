"""Established AutoML systems as external baselines (journal version): FLAML, AutoGluon-Tabular and NiaAML.
Run in their own environment (.venv_ext) by run_journal.py:   python ext_baselines.py METHOD DATASET SEED W
Every system gets the same search data, the same held-out test split and the same wall-clock budget W, with the
clock started after the libraries are imported and the data are loaded. One CPU core per run.
FLAML uses the same three folds and ROC-AUC as the other methods, so its validation loss is comparable.
AutoGluon and NiaAML use their own internal validation, so only their held-out test scores are compared.
Prints one JSON line with the result."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
import sys, json, time, shutil, tempfile, warnings, logging, numpy as np
warnings.filterwarnings("ignore")
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from data import load
from pipeline import auc

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(HERE, ".ext_tmp")

class FixedFolds:
    def __init__(self, folds): self.folds = folds; self.n_splits = len(folds)
    def split(self, X=None, y=None, groups=None): return iter(self.folds)
    def get_n_splits(self, X=None, y=None, groups=None): return len(self.folds)

def test_scores(P, pred, proba):
    s = proba[:, 1] if proba.ndim == 2 and proba.shape[1] == 2 else proba
    return (float(balanced_accuracy_score(P.yte, pred)), float(accuracy_score(P.yte, pred)), float(auc(P.yte, s, np.unique(P.ytr))))

def flaml_run(P, seed, W):
    from flaml import AutoML
    logging.getLogger("flaml").setLevel(logging.ERROR)
    binary = len(np.unique(P.ytr)) == 2
    os.makedirs(TMP, exist_ok=True); log = tempfile.mktemp(dir=TMP, suffix=".log")
    am = AutoML(); t0 = time.time()
    try:
        am.fit(X_train=P.Xtr, y_train=P.ytr, task="classification", metric="roc_auc" if binary else "roc_auc_ovr",
               time_budget=W, n_jobs=1, eval_method="cv", split_type=FixedFolds(P.folds), seed=seed,
               log_file_name=log, verbose=0, retrain_full=True)
        el = time.time() - t0
        traj, best, n = [], np.inf, 0
        for line in open(log):
            try: r = json.loads(line)
            except Exception: continue
            if "validation_loss" not in r: continue
            n += 1; v = float(r["validation_loss"]); t = float(r.get("wall_clock_time", np.nan))
            if v < best: best = v; traj.append((round(t, 3), round(best, 6)))
        tm = test_scores(P, am.predict(P.Xte), am.predict_proba(P.Xte))
        return dict(best=float(am.best_loss), comparable=True, traj=traj, n_full=n, learner=str(am.best_estimator),
                    test_bacc=tm[0], test_acc=tm[1], test_auc=tm[2], elapsed=el)
    finally:
        if os.path.exists(log): os.remove(log)

def autogluon_run(P, seed, W):
    import pandas as pd
    from autogluon.tabular import TabularPredictor
    binary = len(np.unique(P.ytr)) == 2
    cols = [f"f{i}" for i in range(P.Xtr.shape[1])]
    tr = pd.DataFrame(P.Xtr, columns=cols); tr["y"] = P.ytr; te = pd.DataFrame(P.Xte, columns=cols)
    os.makedirs(TMP, exist_ok=True); path = tempfile.mkdtemp(dir=TMP)
    try:
        t0 = time.time()
        pr = TabularPredictor(label="y", problem_type="binary" if binary else "multiclass",
                              eval_metric="roc_auc" if binary else "roc_auc_ovo_macro", path=path, verbosity=0)
        pr.fit(tr, time_limit=W, presets="medium_quality", num_cpus=1, num_gpus=0, ag_args_fit={"random_seed": seed})
        el = time.time() - t0
        tm = test_scores(P, pr.predict(te).to_numpy(), pr.predict_proba(te).to_numpy())
        lb = pr.leaderboard(silent=True)
        return dict(best=float("nan"), comparable=False, val_internal=float(1 - lb["score_val"].max()), traj=[],
                    n_full=int(len(lb)), learner=str(pr.model_best), test_bacc=tm[0], test_acc=tm[1], test_auc=tm[2], elapsed=el)
    finally:
        shutil.rmtree(path, ignore_errors=True)

def niaaml_run(P, seed, W):
    """NiaAML (nature-inspired AutoML: PSO over feature selection, feature transform and classifier). It has no
    time limit, so it is run in rounds of increasing evaluation budget until the wall-clock budget is used;
    the result of the last round that finished in time is kept."""
    import pandas as pd
    from niaaml import PipelineOptimizer
    from niaaml.data import BasicDataReader
    np.random.seed(seed % (2**32 - 1))
    reader = BasicDataReader(x=pd.DataFrame(P.Xtr), y=pd.Series(P.ytr).astype(str))
    t0 = time.time(); best = None; evals = 4; rounds = 0
    while True:
        left = W - (time.time() - t0)
        if left <= 0: break
        po = PipelineOptimizer(data=reader, classifiers=["AdaBoost", "Bagging", "ExtremelyRandomizedTrees", "KNeighbors",
                                                          "LinearSVC", "RandomForest", "DecisionTree", "GaussianNB"],
                               feature_selection_algorithms=["SelectKBest", "SelectPercentile", "VarianceThreshold"],
                               feature_transform_algorithms=["Normalizer", "StandardScaler", "MaxAbsScaler", "QuantileTransformer", "RobustScaler"],
                               log=False)
        ts = time.time()
        pipe = po.run("Accuracy", 5, 5, evals, evals, "ParticleSwarmAlgorithm", "ParticleSwarmAlgorithm")
        if time.time() - t0 > W: break                                       # this round overran the budget: discard it
        best = pipe; rounds += 1; evals *= 2
        if time.time() - ts > left/2: break                                  # the next round would not fit
    el = min(time.time() - t0, W)
    if best is None:                       # no round finished in time: no pipeline found (same rule as for TPOT)
        from sklearn.dummy import DummyClassifier
        pred = DummyClassifier(strategy="prior").fit(P.Xtr, P.ytr).predict(P.Xte)
        cl = np.unique(P.ytr); proba = np.tile(np.bincount(np.searchsorted(cl, P.ytr))/len(P.ytr), (len(pred), 1))
        tm = test_scores(P, pred, proba)
        return dict(best=float("nan"), comparable=False, traj=[], n_full=0, learner="none", failed=True,
                    test_bacc=tm[0], test_acc=tm[1], test_auc=tm[2], elapsed=float(W), auc_from_labels=True)
    pred = np.asarray(best.run(pd.DataFrame(P.Xte))).astype(int)
    from sklearn.preprocessing import label_binarize
    cl = np.unique(P.ytr); proba = label_binarize(pred, classes=cl).astype(float)
    if len(cl) == 2: proba = np.column_stack([1 - pred, pred]).astype(float)
    tm = test_scores(P, pred, proba)
    return dict(best=float("nan"), comparable=False, traj=[], n_full=rounds, learner="niaaml",
                test_bacc=tm[0], test_acc=tm[1], test_auc=tm[2], elapsed=el, auc_from_labels=True)

if __name__ == "__main__":
    m, ds, seed, W = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    P = load(ds)[0]
    fn = {"FLAML": flaml_run, "AG": autogluon_run, "NIAAML": niaaml_run}[m]
    if m == "FLAML": import flaml                                             # import before the clock starts
    elif m == "AG": import autogluon.tabular
    else: import niaaml
    r = fn(P, seed, W)
    r.update(n_low=0, cands=r.get("n_full", 0), infeasible=0, trained_infeasible=0, t_infeasible=float("nan"),
             t_train=float("nan"), search_time=r["elapsed"])
    print(json.dumps(r))
