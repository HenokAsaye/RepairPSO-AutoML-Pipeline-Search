"""TPOT baseline (TPOT 1.x, graph search space) under the same budget and folds as the other methods.
TPOT is a third-party AutoML system and is used only as a baseline; Repair-PSO itself uses no such library."""
import time, warnings, numpy as np
from sklearn.metrics import balanced_accuracy_score
from pipeline import auc, class_scores

POP, GENS = 10, 10            # 10 initial pipelines + 9 generations of 10 offspring = 100 evaluations
TAU_MAX_MIN = 8.0/60          # same per-pipeline time limit as Repair-PSO (tau_max = 8 s)

class FixedFolds:
    """The same three stratified folds that define L_ML for every other method."""
    def __init__(self, folds): self.folds = folds
    def split(self, X=None, y=None, groups=None): return iter(self.folds)
    def get_n_splits(self, X=None, y=None, groups=None): return len(self.folds)

def run_tpot(P, seed, budget=100):
    warnings.filterwarnings("ignore")
    from distributed import Client, LocalCluster
    from tpot import TPOTClassifier
    cluster = LocalCluster(n_workers=1, threads_per_worker=1, processes=False, dashboard_address=None)
    client = Client(cluster)
    try:
        t0 = time.time()
        est = TPOTClassifier(search_space="graph", scorers=["roc_auc_ovr"], scorers_weights=[1], cv=FixedFolds(P.folds),
                             max_time_mins=None, max_eval_time_mins=TAU_MAX_MIN, n_jobs=1, client=client, verbose=0,
                             random_state=int(seed), population_size=POP, generations=GENS)
        est.fit(P.Xtr, P.ytr)
        el = time.time()-t0
        E = est.evaluated_individuals
        loss = (1.0 - E["roc_auc_score"].astype(float)).to_numpy()           # NaN = invalid or timed out
        hist, best = [], np.inf
        for l in loss[:budget]:
            if np.isfinite(l): best = min(best, l)
            hist.append(round(float(best if np.isfinite(best) else 1.0), 6))
        hist += [hist[-1]]*(budget-len(hist))                                # pad if TPOT skipped duplicates
        pipe = est.fitted_pipeline_                                          # refit on all search data by TPOT
        try:
            ba = float(balanced_accuracy_score(P.yte, pipe.predict(P.Xte)))
            s = class_scores(pipe, P.Xte) if not hasattr(pipe, "predict_proba") else pipe.predict_proba(P.Xte)
            au = float(auc(P.yte, s, np.unique(P.ytr)))
        except Exception:
            ba = au = float("nan")
        return dict(best=float(np.nanmin(loss)), hist=hist, n_eval=int(len(E)), test_bacc=ba, test_auc=au,
                    repairs=0, acct_eval_time=el, elapsed=el, n_invalid=int(np.isnan(loss).sum()))
    finally:
        client.close(); cluster.close()
