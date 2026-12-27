"""Encoding Phi, constraint handling and multi-fidelity fitness of Repair-PSO (Section 3 of the paper).
scikit-learn is used ONLY to train the operators inside a decoded pipeline, never to drive the search.

Phase 2 changes (Section 3.2-3.3 of the paper):
  * project():   minimum-distortion orthogonal projection onto the feasible set Omega (Eq. 7), exact over
                 the structural genes (activation and edge genes), replacing the heuristic edge reversal;
  * fidelity:    Problem.evaluate(..., frac) trains on a fixed stratified fraction of every fold's training
                 part (successive-halving rungs 0.2 -> 0.5 -> 1.0), always validating on the full fold;
  * deadline:    every evaluation respects the run's wall-clock deadline (equal wall-clock budgets);
  * soft_exec(): executable version of an infeasible pipeline for the Soft-Penalty ablation.
repair_heuristic() is the Phase-1 repair operator (Algorithm 2 of the Phase-1 report), kept for the ablation.
"""
import time, warnings, numpy as np
warnings.filterwarnings("ignore")
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Normalizer, RobustScaler, QuantileTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score, accuracy_score, roc_auc_score

K, H, HE = 8, 3, 4
D = K*(3+H) + K*(K-1) + 1 + HE            # Eq. (2) -> 109
E0 = K*(3+H); S0 = E0 + K*(K-1)
PRE = ["StandardScaler","MinMaxScaler","Normalizer","PCA","SelectKBest","RobustScaler","QuantileTransformer"]
EST = ["LogisticRegression","RandomForest","ExtraTrees","GradientBoosting","SVM","kNN"]
KAPPA_PRE = np.array([1,1,1,3,1,2,3]); KAPPA_EST = np.array([2,5,4,6,3,2])
KAPPA_MAX = 10.0; LAMBDA = 0.01; TAU_MAX = 8.0; Q = 3
DELTA = 0.01; OFF = 0.5 - DELTA           # a switched-off gene is placed at 0.5 - delta = 0.49
MU_SOFT = 0.1                             # penalty weight of the Soft-Penalty ablation (Eq. 15)
RUNGS = (0.2, 0.5, 1.0)                   # successive-halving training fractions (Eq. 10)

def eidx(i, j): return E0 + i*(K-1) + (j if j < i else j-1)
def aidx(k): return k*(3+H)
def node_ops(x):  return np.minimum(np.floor(np.clip(x[[k*(3+H)+1 for k in range(K)]], 0, 1)*len(PRE)).astype(int), len(PRE)-1)
def est_op(x):    return min(int(np.floor(np.clip(x[S0], 0, 1)*len(EST))), len(EST)-1)
def active(x):    return [k for k in range(K) if x[aidx(k)] >= 0.5]
def cost(x, A):   return KAPPA_EST[est_op(x)] + sum(KAPPA_PRE[node_ops(x)[k]] for k in A)
def active_edges(x, A): return [(i, j) for i in A for j in A if i != j and x[eidx(i, j)] >= 0.5]

def is_acyclic(nodes, edges):
    ind = {k: 0 for k in nodes}; out = {k: [] for k in nodes}
    for i, j in edges: ind[j] += 1; out[i].append(j)
    st = [k for k in nodes if ind[k] == 0]; n = 0
    while st:
        k = st.pop(); n += 1
        for j in out[k]:
            ind[j] -= 1
            if ind[j] == 0: st.append(j)
    return n == len(nodes)

def is_feasible(x):
    xc = np.clip(x, 0, 1); A = active(xc)
    return cost(xc, A) <= KAPPA_MAX and is_acyclic(A, active_edges(xc, A))

# ------------------------------------------------------------------ minimum-distortion projection
def min_fas(nodes, w):
    """Exact minimum-weight feedback arc set by dynamic programming over subsets (Eq. 8).
    nodes: list of node ids (|nodes| <= K = 8); w[(i, j)]: removal cost of active edge i -> j.
    Returns (cost, set of edges to remove). An edge is removed iff it points backwards in the optimal order."""
    n = len(nodes)
    if n < 2: return 0.0, set()
    pos = {k: t for t, k in enumerate(nodes)}
    W = np.zeros((n, n))
    for (i, j), c in w.items(): W[pos[i], pos[j]] = c
    full = 1 << n
    back = np.zeros((n, full))            # back[v, S] = sum of w(v -> u) over u in S
    for S in range(1, full):
        low = (S & -S).bit_length() - 1; prev = S & (S - 1)
        back[:, S] = back[:, prev] + W[:, low]
    f = np.full(full, np.inf); f[0] = 0.0; arg = np.zeros(full, dtype=int)
    for S in range(full):                 # S = set of nodes already placed first in the order
        if not np.isfinite(f[S]): continue
        for v in range(n):
            if S >> v & 1: continue
            T = S | (1 << v); c = f[S] + back[v, S]
            if c < f[T] - 1e-15: f[T] = c; arg[T] = v
    order = []; S = full - 1
    while S: v = arg[S]; order.append(v); S &= ~(1 << v)
    order.reverse(); rank = {nodes[v]: r for r, v in enumerate(order)}
    rem = {(i, j) for (i, j) in w if rank[j] < rank[i]}
    return float(f[full - 1]), rem

def project(x):
    """Minimum-distortion orthogonal projection P_Omega (Eq. 7). Returns (projected x, changed).
    Step 1: box projection, clip to [0,1]. Step 2: over the structural genes only (activation genes a_k and
    edge genes e_ij; operator and hyperparameter genes are never changed) find the feasible point closest in
    squared Euclidean distance: switch off a set S of nodes (a_k -> 0.5-delta) and a set F of edges
    (e_ij -> 0.5-delta) so that the pipeline is within budget and acyclic, minimising
        sum_{k in S} (a_k - (0.5-delta))^2 + sum_{(i,j) in F} (e_ij - (0.5-delta))^2.
    Exact: node subsets are enumerated in order of increasing cost with branch-and-bound, and for each the
    optimal F is the minimum-weight feedback arc set of the remaining graph (min_fas)."""
    x = np.clip(x, 0, 1); A = active(x); E = active_edges(x, A)
    if cost(x, A) <= KAPPA_MAX and is_acyclic(A, E): return x, False
    ops = node_ops(x); ce = KAPPA_EST[est_op(x)]
    n = len(A); cands = []
    for m in range(1 << n):               # m = nodes switched off
        off = [A[t] for t in range(n) if m >> t & 1]
        if ce + sum(KAPPA_PRE[ops[k]] for k in A if k not in off) > KAPPA_MAX: continue
        cands.append((sum((x[aidx(k)] - OFF)**2 for k in off), len(off), m, off))
    cands.sort(key=lambda c: (c[0], c[1], c[2]))
    best = (np.inf, None, None)
    for nc, _, _, off in cands:
        if nc >= best[0]: break           # branch and bound: no cheaper solution remains
        keep = [k for k in A if k not in off]; Ek = [(i, j) for (i, j) in E if i in keep and j in keep]
        if is_acyclic(keep, Ek): fc, rem = 0.0, set()
        else: fc, rem = min_fas(keep, {(i, j): (x[eidx(i, j)] - OFF)**2 for (i, j) in Ek})
        if nc + fc < best[0]: best = (nc + fc, off, rem)
    _, off, rem = best
    for k in off: x[aidx(k)] = OFF
    for (i, j) in rem: x[eidx(i, j)] = OFF
    return x, True

def repair_heuristic(x, v, boundary=True, structural=True):
    """Phase-1 repair operator (Algorithm 2 of the Phase-1 report): boundary clip with velocity reset,
    reversal of every edge against the order keys, greedy removal of the most expensive node. Returns x, v, changed."""
    x = x.copy(); v = v.copy(); changed = False
    if boundary:
        out = (x < 0) | (x > 1)
        x[out] = np.clip(x[out], 0, 1); v[out] = 0.0
    if not structural: return x, v, False
    act = active(x)
    order = sorted(act, key=lambda k: (min(max(x[k*(3+H)+2], 0.0), 1.0), k)); rank = {k: r for r, k in enumerate(order)}
    for i in act:
        for j in act:
            if i == j or x[eidx(i, j)] < 0.5 or rank[j] > rank[i]: continue
            changed = True
            if x[eidx(j, i)] >= 0.5:
                if x[eidx(i, j)] <= x[eidx(j, i)]: x[eidx(i, j)] = OFF
                else: x[eidx(j, i)] = OFF
            if x[eidx(i, j)] >= 0.5:
                x[eidx(j, i)] = x[eidx(i, j)]; x[eidx(i, j)] = OFF
    A = list(act); ops = node_ops(x)
    while cost(x, A) > KAPPA_MAX:
        ks = max(A, key=lambda k: (KAPPA_PRE[ops[k]], -k)); x[ks*(3+H)] = OFF; A.remove(ks); changed = True
    return x, v, changed

# ------------------------------------------------------------------ decoding
def decode(x):
    xc = np.clip(x, 0, 1)
    act = active(xc); ops = node_ops(xc)
    nodes = {k: (int(ops[k]), tuple(np.round(xc[k*(3+H)+3:k*(3+H)+3+H], 3))) for k in act}
    edges = tuple((i, j) for i in act for j in act if i != j and xc[eidx(i, j)] >= 0.5)
    rk = {k: (xc[k*(3+H)+2], k) for k in act}
    return dict(nodes=nodes, edges=edges, est=est_op(xc), ez=tuple(np.round(xc[S0+1:S0+1+HE], 3)), rk=rk)

def topo(cfg):
    """Kahn's algorithm; returns a topological order or None if the graph is cyclic."""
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

def soft_exec(x):
    """Soft-Penalty ablation: the infeasible genotype is NOT repaired. To train it at all, edges that close a
    cycle are skipped (greedily, in node-index order) and an over-budget pipeline is trained as it is.
    Returns (cfg, violation V) with V = (#skipped edges)/K + max(0, kappa - kappa_max)/kappa_max (Eq. 15)."""
    cfg = decode(x); nodes = list(cfg["nodes"]); kept = []
    for e in cfg["edges"]:
        if is_acyclic(nodes, kept + [e]): kept.append(e)
    skipped = len(cfg["edges"]) - len(kept); cfg["edges"] = tuple(kept)
    V = skipped/K + max(0.0, cfg_cost(cfg) - KAPPA_MAX)/KAPPA_MAX
    return cfg, V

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

class OutOfTime(Exception):
    """Raised when the wall-clock budget of a run is spent; the evaluation in progress is discarded."""

class Problem:
    """Fitness f(theta) = L_ML + lambda*Penalty (Eqs. 3-4) on one dataset: q = 3 fixed folds, L_ML = 1 - ROC-AUC.
    At fidelity r < 1 every fold's training part is replaced by a fixed stratified subsample of size r (Eq. 10);
    validation always uses the complete validation part of the fold."""
    def __init__(self, Xtr, ytr, Xte, yte, folds):
        self.Xtr, self.ytr, self.Xte, self.yte, self.folds = Xtr, ytr, Xte, yte, folds
        self.cache = {}; self.deadline = np.inf
        self.tau = TAU_MAX*len(folds)/Q          # per-pipeline time limit, scaled if more than Q folds are used
        rng = np.random.default_rng(12345); self.sub = {1.0: [tr for tr, _ in folds]}
        for r in RUNGS[:-1]:
            subs = []
            for tr, _ in folds:
                keep = []
                for c in np.unique(ytr[tr]):
                    idx = tr[ytr[tr] == c]; keep.append(rng.permutation(idx)[:max(2, int(np.ceil(r*len(idx))))])
                subs.append(np.sort(np.concatenate(keep)))
            self.sub[r] = subs
    def reset(self, deadline=np.inf):
        """Start of a run: empty the evaluation cache (no evaluations are shared between runs) and set the deadline."""
        self.cache = {}; self.deadline = deadline
    def loss(self, cfg, frac=1.0):
        """Returns (L_ML, timed_out, training_time, cached). Raises OutOfTime if the run's deadline passes;
        the deadline is checked before training and after every fold."""
        key = (cfg_key(cfg), frac)
        if key in self.cache: return self.cache[key] + (True,)
        if time.time() >= self.deadline: raise OutOfTime
        order = topo(cfg); t0 = time.time(); losses = []; timeout = False
        try:
            for (tr, va), trs in zip(self.folds, self.sub[frac]):
                _, s, cl = fit_predict(cfg, order, self.Xtr[trs], self.ytr[trs], self.Xtr[va])
                losses.append(1 - auc(self.ytr[va], s, cl))
                if time.time() >= self.deadline: raise OutOfTime
                if time.time()-t0 > self.tau: timeout = True; break
            L = 1.0 if timeout else float(np.mean(losses))
        except OutOfTime: raise
        except Exception:
            L = 1.0; timeout = False
        res = (L, timeout, time.time()-t0); self.cache[key] = res
        return res + (False,)
    def fitness(self, cfg, frac=1.0):
        """f = L_ML + lambda*(|V|/K + I[timeout]) (Eqs. 3-4). Returns (f, training_time, cached)."""
        L, to, dt, cached = self.loss(cfg, frac)
        return L + LAMBDA*(len(cfg["nodes"])/K + (1.0 if to else 0.0)), (0.0 if cached else dt), cached
    def test_metrics(self, cfg):
        """Refit on all search data, score once on the held-out test split: (balanced acc., accuracy, ROC-AUC)."""
        order = topo(cfg)
        if order is None: return float("nan"), float("nan"), float("nan")
        try:
            p, s, cl = fit_predict(cfg, order, self.Xtr, self.ytr, self.Xte)
            return float(balanced_accuracy_score(self.yte, p)), float(accuracy_score(self.yte, p)), float(auc(self.yte, s, cl))
        except Exception:
            return float("nan"), float("nan"), float("nan")
