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
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "openml_cache")

def load_xy(name):
    d = fetch_openml(data_id=OPENML_IDS[name], as_frame=True, parser="liac-arff", data_home=CACHE)
    X = d.data.copy()
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    X[num] = X[num].astype(float).fillna(X[num].median())                    # numeric: median imputation
    X = pd.get_dummies(X, columns=cat, dummy_na=False, dtype=float)           # categorical: one-hot encoding
    y = pd.Series(d.target).astype("category").cat.codes.to_numpy()
    return X.to_numpy(dtype=float), y, dict(n=len(y), features=d.data.shape[1], encoded=X.shape[1],
                                          categorical=len(cat), classes=len(np.unique(y)))

def split(X, y):
    """70/30 stratified split with a fixed seed, and 3 fixed stratified folds of the search data."""
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=0).split(Xtr, ytr))
    return Xtr, Xte, ytr, yte, folds

def load(name):
    X, y, info = load_xy(name)
    Xtr, Xte, ytr, yte, folds = split(X, y)
    return Problem(Xtr, ytr, Xte, yte, folds), info
