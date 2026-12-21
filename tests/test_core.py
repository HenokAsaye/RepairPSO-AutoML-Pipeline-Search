"""Unit tests for the encoding, the projection, the Phase-1 repair operator and the experiment set-up.
Run from the code folder:  python -m pytest tests   or   python tests/test_core.py"""
import os, sys, itertools
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pipeline import (D, K, H, S0, KAPPA_MAX, KAPPA_EST, PRE, EST, OFF, project, repair_heuristic, decode, topo,
                      cost, cfg_cost, eidx, aidx, node_ops, est_op, active, active_edges, is_feasible, min_fas, soft_exec)
from run import stream


def walkthrough_vector():
    """The two-node example of Section 3.5: v1 = RobustScaler (pi=0.70), v2 = PCA (pi=0.30), edges
    e12 = 0.80 and e21 = 0.60 (a 2-cycle), estimator = gradient boosting (cost 6 + 2 + 3 = 11 > 10)."""
    x = np.full(D, 0.2)
    x[0], x[1], x[2] = 0.60, 0.75, 0.70
    x[6], x[7], x[8] = 0.90, 0.50, 0.30
    x[eidx(0, 1)], x[eidx(1, 0)] = 0.80, 0.60
    x[S0] = 0.55
    return x


def test_walkthrough_operators_and_cost():
    x = walkthrough_vector(); ops = node_ops(x)
    assert PRE[ops[0]] == "RobustScaler" and PRE[ops[1]] == "PCA" and EST[est_op(x)] == "GradientBoosting"
    assert cost(x, [0, 1]) == 11 > KAPPA_MAX and not is_feasible(x)


def test_walkthrough_projection():
    """Budget: switching off v1 costs (0.60-0.49)^2 = 0.0121 < (0.90-0.49)^2 = 0.1681 for v2, and also removes
    the cycle, so the projection switches off v1 only and touches no edge gene."""
    x = walkthrough_vector(); xp, changed = project(x)
    assert changed and is_feasible(xp)
    assert xp[0] == OFF and xp[6] == 0.90
    assert xp[eidx(0, 1)] == 0.80 and xp[eidx(1, 0)] == 0.60
    assert abs(((xp - x)**2).sum() - 0.0121) < 1e-12


def test_feasible_points_are_not_moved():
    rng = np.random.default_rng(1)
    for _ in range(300):
        x = rng.random(D)
        if is_feasible(x):
            xp, ch = project(x); assert not ch and np.array_equal(xp, x)


def test_projection_feasible_and_never_worse_than_phase1_repair():
    rng = np.random.default_rng(0)
    for _ in range(500):
        x = rng.uniform(-0.3, 1.3, D); xc = np.clip(x, 0, 1)
        xp, _ = project(x); xh, _, _ = repair_heuristic(x, np.zeros(D))
        assert is_feasible(xp) and is_feasible(xh)
        assert ((xp - xc)**2).sum() <= ((xh - xc)**2).sum() + 1e-12
        assert np.array_equal(np.delete(xp, [aidx(k) for k in range(K)] + list(range(eidx(0, 1), S0))),
                              np.delete(xc, [aidx(k) for k in range(K)] + list(range(eidx(0, 1), S0))))  # only structural genes move


def test_projection_is_exact_against_brute_force():
    rng = np.random.default_rng(2); n = 0
    while n < 300:
        x = rng.random(D); x[[aidx(k) for k in range(K)]] = np.where(rng.random(K) < 0.4, 0.5 + 0.5*rng.random(K), 0.2)
        A = active(x); E = active_edges(x, A)
        if len(A) + len(E) > 11: continue
        genes = [aidx(k) for k in A] + [eidx(i, j) for i, j in E]; best = np.inf
        for r in range(len(genes) + 1):
            for S in itertools.combinations(genes, r):
                z = x.copy(); z[list(S)] = OFF
                if is_feasible(z): best = min(best, ((z - x)**2).sum())
        xp, _ = project(x); assert abs(((xp - x)**2).sum() - best) < 1e-12; n += 1


def test_min_fas_three_cycle():
    c, rem = min_fas([0, 1, 2], {(0, 1): 0.3, (1, 2): 0.1, (2, 0): 0.2})
    assert rem == {(1, 2)} and abs(c - 0.1) < 1e-12


def test_phase1_repair_walkthrough():
    x = walkthrough_vector(); x[eidx(1, 0)] = 0.20; x[6] = 0.60
    xr, _, changed = repair_heuristic(x, np.zeros(D))
    assert changed and xr[eidx(0, 1)] == OFF and xr[eidx(1, 0)] == 0.80 and xr[6] == OFF


def test_soft_exec_executable_and_penalised():
    x = walkthrough_vector(); cfg, V = soft_exec(x)
    assert topo(cfg) is not None and abs(V - (1/K + 1/KAPPA_MAX)) < 1e-12


def test_every_estimator_fits_the_budget_alone():
    assert KAPPA_EST.max() <= KAPPA_MAX


def test_random_streams_independent_and_reproducible():
    a = stream("vehicle", "RS", 0).random(5); b = stream("vehicle", "RPSO", 0).random(5); c = stream("vehicle", "RS", 0).random(5)
    assert not np.allclose(a, b) and np.allclose(a, c)


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests: t(); print("ok ", t.__name__)
    print(f"all {len(tests)} tests passed")
