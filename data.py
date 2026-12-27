"""Datasets of the OpenML-CC18 suite used in the experiments (three of them are also in the AutoML Benchmark).
Imputation and categorical encoding are applied once before the search (Section 3.1), so every
pipeline operator receives a numeric matrix. Downloads are cached in openml_cache/."""
import os, numpy as np, pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, StratifiedKFold
from pipeline import Problem

# name -> OpenML data id. All five belong to the OpenML-CC18 benchmark suite (study 99); the first three are also
# in the AutoML Benchmark (AMLB, study 271) and were used in Phase 1.
OPENML_IDS = {"blood_transfusion": 1464, "credit_g": 31, "vehicle": 54, "diabetes": 37, "qsar_biodeg": 1494}
# Confirmatory study: 16 further OpenML-CC18 datasets, four of them with more than 10,000 rows.
NEW_IDS = {"climate": 40994, "wdbc": 1510, "ilpd": 1480, "credit_approval": 29, "banknote": 1462, "pc4": 1049,
           "kc1": 1067, "segment": 40984, "ozone": 1487, "spambase": 44, "churn": 40701, "phoneme": 1489,
           "phishing": 4534, "bank_marketing": 1461, "electricity": 151, "adult": 1590}
ALL_IDS = {**OPENML_IDS, **NEW_IDS}
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "openml_cache")

def load_xy(name):
    """Encoded data of one dataset. The first call parses the OpenML file and stores the encoded arrays in
    openml_cache/encoded/<name>.npz; later calls read that file (same arrays, much faster)."""
    import json
    npz = os.path.join(CACHE, "encoded", name + ".npz")
    if os.path.exists(npz):
        z = np.load(npz); return z["X"], z["y"], json.loads(str(z["info"]))
    X, y, info = _load_xy_openml(name)
    os.makedirs(os.path.dirname(npz), exist_ok=True); tmp = npz + f".{os.getpid()}.tmp.npz"
    np.savez(tmp, X=X, y=y, info=json.dumps(info)); os.replace(tmp, npz)
    return X, y, info

def _load_xy_openml(name):
    d = fetch_openml(data_id=ALL_IDS[name], as_frame=True, parser="liac-arff", data_home=CACHE)
    X = d.data.copy()
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    X[num] = X[num].astype(float).fillna(X[num].median())                    # numeric: median imputation
    X = pd.get_dummies(X, columns=cat, dummy_na=False, dtype=float)           # categorical: one-hot encoding
    y = pd.Series(d.target).astype("category").cat.codes.to_numpy()
    return X.to_numpy(dtype=float), y, dict(n=len(y), features=d.data.shape[1], encoded=X.shape[1],
                                          categorical=len(cat), classes=len(np.unique(y)))

def split(X, y, repeats=1):
    """70/30 stratified split with a fixed seed, and 3 fixed stratified folds of the search data
    (repeats > 1: repeated 3-fold cross-validation with differently shuffled folds)."""
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    folds = [f for r in range(repeats) for f in StratifiedKFold(3, shuffle=True, random_state=r).split(Xtr, ytr)]
    return Xtr, Xte, ytr, yte, folds

def load(name, repeats=1):
    X, y, info = load_xy(name)
    Xtr, Xte, ytr, yte, folds = split(X, y, repeats)
    return Problem(Xtr, ytr, Xte, yte, folds), info
