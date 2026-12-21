"""Encoding Phi, repair R and fitness of Repair-PSO (Section 2.1-2.2). sklearn is used ONLY to train
the operators inside a decoded pipeline, never to drive the search.
Fitness: L_ML = 1 - macro one-vs-rest ROC-AUC averaged over q folds (the metric of this problem)."""
import time, warnings, numpy as np
warnings.filterwarnings("ignore")
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Normalizer, RobustScaler, QuantileTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

K, H, HE = 8, 3, 4
D = K*(3+H) + K*(K-1) + 1 + HE            # Eq. (2) -> 109
E0 = K*(3+H); S0 = E0 + K*(K-1)
PRE = ["StandardScaler","MinMaxScaler","Normalizer","PCA","SelectKBest","RobustScaler","QuantileTransformer"]
EST = ["LogisticRegression","RandomForest","ExtraTrees","GradientBoosting","SVM","kNN"]
KAPPA_PRE = np.array([1,1,1,3,1,2,3]); KAPPA_EST = np.array([2,5,4,6,3,2])
KAPPA_MAX = 10.0; LAMBDA = 0.01; TAU_MAX = 8.0; Q = 3

def eidx(i, j): return E0 + i*(K-1) + (j if j < i else j-1)
# Operator indices are read from genes clipped to [0,1], exactly as decode() reads them. Without the clip,
# a gene below 0 (possible in ablation V2, which skips boundary repair) gave a negative index that wrapped
# around to the end of the cost table, so repair charged the cost of a different operator than the one built.
def node_ops(x):  return np.minimum(np.floor(np.clip(x[[k*(3+H)+1 for k in range(K)]], 0, 1)*len(PRE)).astype(int), len(PRE)-1)
def est_op(x):    return min(int(np.floor(np.clip(x[S0], 0, 1)*len(EST))), len(EST)-1)
def cost(x, A):
    return KAPPA_EST[est_op(x)] + sum(KAPPA_PRE[node_ops(x)[k]] for k in A)

def repair(x, v, boundary=True, structural=True):
    """Algorithm 2. Returns x, v, changed_structure(bool)."""
    x = x.copy(); v = v.copy(); changed = False
    if boundary:
        out = (x < 0) | (x > 1)
        x[out] = np.clip(x[out], 0, 1); v[out] = 0.0
    if not structural: return x, v, False
    act = [k for k in range(K) if x[k*(3+H)] >= 0.5]
    order = sorted(act, key=lambda k: (min(max(x[k*(3+H)+2], 0.0), 1.0), k)); rank = {k: r for r, k in enumerate(order)}
    for i in act:
        for j in act:
            if i == j or x[eidx(i, j)] < 0.5 or rank[j] > rank[i]: continue
            changed = True
            if x[eidx(j, i)] >= 0.5:                      # both directions active
                if x[eidx(i, j)] <= x[eidx(j, i)]: x[eidx(i, j)] = 0.49
                else: x[eidx(j, i)] = 0.49
            if x[eidx(i, j)] >= 0.5:                      # backward edge still active -> reverse
                x[eidx(j, i)] = x[eidx(i, j)]; x[eidx(i, j)] = 0.49
    A = list(act); ops = node_ops(x)
    while cost(x, A) > KAPPA_MAX:
        ks = max(A, key=lambda k: (KAPPA_PRE[ops[k]], -k)); x[ks*(3+H)] = 0.49; A.remove(ks); changed = True
    return x, v, changed

def decode(x):
    xc = np.clip(x, 0, 1)
    act = [k for k in range(K) if xc[k*(3+H)] >= 0.5]; ops = node_ops(xc)
    nodes = {k: (int(ops[k]), tuple(np.round(xc[k*(3+H)+3:k*(3+H)+3+H], 3))) for k in act}
    edges = tuple((i, j) for i in act for j in act if i != j and xc[eidx(i, j)] >= 0.5)
    rk = {k: (xc[k*(3+H)+2], k) for k in act}
    return dict(nodes=nodes, edges=edges, est=est_op(xc), ez=tuple(np.round(xc[S0+1:S0+1+HE], 3)), rk=rk)

def topo(cfg):
    """Kahn; returns order or None if cyclic."""
    ind = {k: 0 for k in cfg["nodes"]}
    for i, j in cfg["edges"]: ind[j] += 1
    ready = sorted([k for k in ind if ind[k] == 0], key=lambda k: cfg["rk"][k]); out = []
    while ready:
        k = ready.pop(0); out.append(k)
        for (i, j) in cfg["edges"]:
            if i == k:
                ind[j] -= 1
                if ind[j] == 0: ready.append(j)
        ready.sort(key=lambda k: cfg["rk"][k])
    return out if len(out) == len(ind) else None

def cfg_cost(cfg): return KAPPA_EST[cfg["est"]] + sum(KAPPA_PRE[o] for o, _ in cfg["nodes"].values())
def cfg_key(cfg): return (tuple(sorted(cfg["nodes"].items())), cfg["edges"], cfg["est"], cfg["ez"])
lin = lambda z, lo, hi: lo + z*(hi-lo)
log = lambda z, lo, hi: float(np.exp(np.log(lo) + z*(np.log(hi)-np.log(lo))))

def make_op(o, z, m, n):
    if o == 0: return StandardScaler()
    if o == 1: return MinMaxScaler()
    if o == 2: return Normalizer(norm=["l1","l2","max"][min(int(z[0]*3), 2)])
    if o == 3: return PCA(n_components=max(1, int(lin(z[0], .3, 1.)*min(n, m))), whiten=z[1] > .5)
    if o == 4: return SelectKBest(f_classif, k=max(1, int(np.ceil(lin(z[0], .2, 1.)*m))))
    if o == 5: return RobustScaler(with_centering=z[0] > .5)
    return QuantileTransformer(n_quantiles=max(10, min(100, n)), output_distribution="normal" if z[0] > .5 else "uniform")

def make_est(e, z, seed=0):
    if e == 0: return LogisticRegression(C=log(z[0], 1e-3, 1e2), max_iter=200)
    if e in (1, 2):
        cls = RandomForestClassifier if e == 1 else ExtraTreesClassifier
        return cls(n_estimators=int(lin(z[0], 10, 30)), max_depth=int(lin(z[1], 2, 15)), min_samples_leaf=int(lin(z[2], 1, 10)),
                   max_features=lin(z[3], .2, 1.), random_state=seed)
    if e == 3: return GradientBoostingClassifier(n_estimators=int(lin(z[0], 10, 25)), learning_rate=log(z[1], .02, .5),
                                                 max_depth=int(lin(z[2], 1, 3)), subsample=lin(z[3], .5, 1.), random_state=seed)
    if e == 4: return SVC(C=log(z[0], 1e-2, 1e1), gamma=log(z[1], 1e-4, 1.), kernel="rbf" if z[2] > .5 else "linear", max_iter=2000, probability=False)
    return KNeighborsClassifier(n_neighbors=int(lin(z[0], 1, 25)), weights="distance" if z[1] > .5 else "uniform", p=1 if z[2] > .5 else 2)

def class_scores(est, X):
    """Class scores for ROC-AUC: predict_proba where available; otherwise (SVC) the decision function,
    turned into a row-normalised softmax for multi-class problems."""
    if not (isinstance(est, SVC) and not est.probability):
        return est.predict_proba(X)
    d = est.decision_function(X)
    if d.ndim == 1: return d
    e = np.exp(d - d.max(1, keepdims=True)); return e/e.sum(1, keepdims=True)

def auc(y, s, classes):
    """Macro one-vs-rest ROC-AUC (plain ROC-AUC for two classes)."""
    if s.ndim == 1: return roc_auc_score(y, s)
    if s.shape[1] == 2: return roc_auc_score(y, s[:, 1])
    s = s/np.maximum(s.sum(1, keepdims=True), 1e-12)
    return roc_auc_score(y, s, multi_class="ovr", average="macro", labels=classes)

def fit_predict(cfg, order, Xtr, ytr, Xte):
    """Trains the decoded pipeline on (Xtr, ytr); returns predicted labels, class scores and class labels for Xte."""
    otr, ote = {}, {}; preds = {k: [] for k in order}
    for i, j in cfg["edges"]: preds[j].append(i)
    hasout = {i for i, _ in cfg["edges"]}
    for k in order:
        a = np.hstack([otr[p] for p in preds[k]]) if preds[k] else Xtr
        b = np.hstack([ote[p] for p in preds[k]]) if preds[k] else Xte
        o, z = cfg["nodes"][k]; op = make_op(o, z, a.shape[1], a.shape[0])
        otr[k] = op.fit_transform(a, ytr); ote[k] = op.transform(b)
    sinks = [k for k in order if k not in hasout]
    Ftr = np.hstack([otr[k] for k in sinks]) if sinks else Xtr
    Fte = np.hstack([ote[k] for k in sinks]) if sinks else Xte
    Ftr = np.nan_to_num(Ftr, posinf=1e6, neginf=-1e6); Fte = np.nan_to_num(Fte, posinf=1e6, neginf=-1e6)
    est = make_est(cfg["est"], cfg["ez"])
    est.fit(Ftr, ytr)
    return est.predict(Fte), class_scores(est, Fte), est.classes_

class Problem:
    """Fitness f(theta)=L_ML+lambda*Penalty (Eqs. 3-4) on one dataset, q=3 fixed folds, L_ML = 1 - ROC-AUC."""
    def __init__(self, Xtr, ytr, Xte, yte, folds):
        self.Xtr, self.ytr, self.Xte, self.yte, self.folds = Xtr, ytr, Xte, yte, folds
        self.cache = {}; self.n_eval = 0
    def evaluate(self, x, enforce_feasible=False):
        """Returns (fitness, accounted_time). If enforce_feasible, infeasible (cyclic / over-budget) pipelines
        get the worst loss without training (penalty scheme used only by ablation V3)."""
        self.n_eval += 1; cfg = decode(x); nv = len(cfg["nodes"])
        order = topo(cfg)
        if order is None or cfg_cost(cfg) > KAPPA_MAX:
            return 1.0 + LAMBDA*nv/K, 0.0
        key = cfg_key(cfg)
        if key in self.cache: return self.cache[key]
        t0 = time.time(); losses = []; timeout = False
        try:
            for tr, va in self.folds:
                _, s, cl = fit_predict(cfg, order, self.Xtr[tr], self.ytr[tr], self.Xtr[va])
                losses.append(1 - auc(self.ytr[va], s, cl))
                if time.time()-t0 > TAU_MAX: timeout = True; break
            L = 1.0 if timeout else float(np.mean(losses))
        except Exception:
            L = 1.0; timeout = False
        dt = time.time()-t0
        res = (L + LAMBDA*(nv/K + (1.0 if timeout else 0.0)), dt); self.cache[key] = res
        return res
    def test_metrics(self, x):
        cfg = decode(x); order = topo(cfg)
        if order is None: return float("nan"), float("nan")
        try:
            p, s, cl = fit_predict(cfg, order, self.Xtr, self.ytr, self.Xte)
            return float(balanced_accuracy_score(self.yte, p)), float(auc(self.yte, s, cl))
        except Exception:
            return float("nan"), float("nan")
