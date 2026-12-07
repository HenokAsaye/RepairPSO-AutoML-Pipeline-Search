"""Unit tests for the encoding, the repair operator and the experiment set-up.
Run from the code folder:  python -m pytest tests   or   python tests/test_core.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pipeline import (D, K, H, S0, KAPPA_MAX, KAPPA_EST, PRE, EST, repair, decode, topo, cost, cfg_cost,
                      eidx, node_ops, est_op)
from run import stream


def walkthrough_vector():
    """The two-node example of Section 3.4: v1 = RobustScaler (pi=0.70), v2 = PCA (pi=0.30),
    active edge e12 = 0.80 against the order, estimator = gradient boosting."""
    x = np.full(D, 0.2)
    x[0], x[1], x[2] = 0.60, 0.75, 0.70
    x[6], x[7], x[8] = 0.60, 0.50, 0.30
    x[eidx(0, 1)], x[eidx(1, 0)] = 0.80, 0.20
    x[S0] = 0.55
    return x


def test_walkthrough_operators_and_cost():
    x = walkthrough_vector(); ops = node_ops(x)
    assert PRE[ops[0]] == "RobustScaler" and PRE[ops[1]] == "PCA" and EST[est_op(x)] == "GradientBoosting"
    assert cost(x, [0, 1]) == 11 > KAPPA_MAX


def test_walkthrough_acyclicity_and_budget_repair():
    xr, _, changed = repair(walkthrough_vector(), np.zeros(D))
    assert changed
    assert xr[eidx(0, 1)] == 0.49 and xr[eidx(1, 0)] == 0.80      # edge reversed, e12 set to 0.49
    assert xr[6] == 0.49 and xr[0] == 0.60                         # most expensive node v2 deactivated
    assert cost(xr, [0]) == 8 <= KAPPA_MAX


def test_boundary_repair_clips_and_zeroes_velocity():
    x = np.full(D, 0.5); x[3] = 1.036; x[4] = -0.2
    v = np.full(D, 0.1)
    xr, vr, _ = repair(x, v, structural=False)
    assert xr[3] == 1.0 and xr[4] == 0.0 and vr[3] == 0.0 and vr[4] == 0.0 and vr[5] == 0.1


def test_repair_always_gives_feasible_pipelines():
    """With and without boundary repair (ablation V2): acyclic, within budget, and the cost that repair
    checks equals the cost of the pipeline that is built."""
    rng = np.random.default_rng(0)
    for boundary in (True, False):
        for _ in range(500):
            x = rng.uniform(-0.4, 1.4, D)
            xr, _, _ = repair(x, np.zeros(D), boundary=boundary)
            cfg = decode(xr)
            act = [k for k in range(K) if xr[k*(3+H)] >= 0.5]
            assert topo(cfg) is not None
            assert cfg_cost(cfg) <= KAPPA_MAX
            assert cost(xr, act) == cfg_cost(cfg)


def test_every_estimator_fits_the_budget_alone():
    assert KAPPA_EST.max() <= KAPPA_MAX


def test_random_streams_independent_and_reproducible():
    a = stream("vehicle", "RS", 0).random(5); b = stream("vehicle", "PSO", 0).random(5); c = stream("vehicle", "RS", 0).random(5)
    assert not np.allclose(a, b) and np.allclose(a, c)


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests: t(); print("ok ", t.__name__)
    print(f"all {len(tests)} tests passed")
