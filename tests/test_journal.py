"""Unit tests for the code added for the journal version: DE, CMA-ES, the proposal budget, repeated folds, the
native SMAC3 space and the scaling benchmark. They use a small synthetic dataset, so they run in a few seconds.
Run from the code folder:  python -m pytest tests   or   python tests/test_journal.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold, train_test_split
import pipeline as pl
from pipeline import Problem, is_feasible, project, D
from optimizers import de_rand, cmaes, repair_pso
import data, scaling


def small_problem(n_folds=3, seed=0):
    X, y = make_classification(n_samples=240, n_features=6, n_informative=4, random_state=seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    folds = list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(Xtr, ytr))
    return Problem(Xtr, ytr, Xte, yte, folds)


def test_de_and_cmaes_return_feasible_pipelines():
    for opt in (de_rand, cmaes):
        ev = opt(small_problem(), np.random.default_rng(1), 4.0)
        assert np.isfinite(ev.best) and ev.bcfg is not None and ev.n_full > 0
        assert ev.trained_infeasible == 0                     # every trained candidate was projected first
        assert all(b[1] <= a[1] for a, b in zip(ev.traj, ev.traj[1:]))   # best-so-far never increases


def test_proposal_budget_is_respected():
    ev = repair_pso(small_problem(), np.random.default_rng(2), 60.0, handling="death", sh=False, max_cands=30)
    assert ev.cands == 30 and ev.elapsed() < 60.0
    assert ev.n_full <= 30 - ev.infeasible                    # rejected candidates are counted but never trained


def test_projection_feasible_under_tight_limit():
    old = pl.KAPPA_MAX
    try:
        pl.KAPPA_MAX = 6
        rng = np.random.default_rng(3)
        for _ in range(200):
            x, _ = project(rng.random(D)); assert is_feasible(x)
    finally:
        pl.KAPPA_MAX = old


def test_repeated_folds_are_disjoint_within_each_repeat():
    X, y = make_classification(n_samples=300, random_state=0)
    Xtr, Xte, ytr, yte, folds = data.split(X, y, repeats=2)
    assert len(folds) == 6
    for r in range(2):
        val = np.concatenate([v for _, v in folds[3*r:3*r + 3]])
        assert len(val) == len(set(val)) == len(ytr)          # each repeat partitions the search data
    assert not all(np.array_equal(a[1], b[1]) for a, b in zip(folds[:3], folds[3:]))
    assert Problem(Xtr, ytr, Xte, yte, folds).tau == 2*pl.TAU_MAX   # time limit scales with the number of folds


def test_generic_projection_matches_experiment_projection_at_K8():
    assert scaling.check_against_pipeline(n=60, seed=4) < 1e-12


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests: t(); print("ok ", t.__name__)
    print(f"all {len(tests)} tests passed")
