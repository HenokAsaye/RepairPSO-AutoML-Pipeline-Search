"""From-scratch optimisers on the encoding of Section 3.1 (NumPy only; no metaheuristic library), all run under
the same wall-clock budget W per run (Section 4.1). Every method stops when W seconds have passed; an evaluation
that is still running at that moment is discarded.

Repair-PSO (Phase 2, Algorithm 1 of the paper) = PSO + minimum-distortion projection (pipeline.project)
+ Baldwinian velocity synchronisation + successive-halving fidelity rungs. Switches give the ablation variants."""
import time, numpy as np
from pipeline import (D, project, repair_heuristic, decode, soft_exec, is_feasible, OutOfTime, RUNGS, MU_SOFT)

W_MAX, W_MIN, C1, C2, VMAX, PM, SIGM = 0.9, 0.4, 1.5, 1.5, 0.2, 0.1, 0.1
N_SWARM = 20                      # swarm / population size of every population-based method
DE_F, DE_CR, DE_P, DE_STAG = 0.5, 0.9, 0.2, 3   # DE/current-to-pbest/1 hybrid (Eq. 12)

class Tracker:
    """Wall-clock budget, best-so-far trajectory (time-stamped, full-fidelity evaluations only) and counters."""
    def __init__(self, P, W, max_cands=None):
        self.P, self.W, self.max_cands = P, W, max_cands; self.t0 = time.time(); P.reset(self.t0 + W)
        self.best, self.bcfg, self.traj = np.inf, None, []
        self.n_full = self.n_low = 0           # pipelines trained at full / reduced fidelity (cache hits excluded)
        self.n_calls = 0                       # fitness calls including cache hits of identical pipelines
        self.cands = self.infeasible = 0       # candidate positions produced / infeasible before handling
        self.trained_infeasible = 0; self.t_infeasible = 0.0; self.t_train = 0.0
    def elapsed(self): return time.time() - self.t0
    def left(self): return self.elapsed() < self.W and (self.max_cands is None or self.cands < self.max_cands)
    def progress(self):
        """Fraction of the budget used: wall-clock time, or candidate proposals under a proposal budget."""
        p = self.elapsed()/self.W
        if self.max_cands: p = max(p, self.cands/self.max_cands)
        return min(1.0, p)
    def note(self, f, cfg, feasible=True):
        if feasible and f < self.best:
            self.best, self.bcfg = f, cfg; self.traj.append((round(self.elapsed(), 3), round(f, 6)))
    def eval(self, cfg, frac=1.0, feasible=True):
        """Fitness of a decoded pipeline at fidelity frac. Only feasible full-fidelity results enter the trajectory."""
        f, dt, cached = self.P.fitness(cfg, frac); self.t_train += dt; self.n_calls += 1
        if not cached:
            if frac == 1.0: self.n_full += 1
            else: self.n_low += 1
            if not feasible: self.trained_infeasible += 1; self.t_infeasible += dt
        if frac == 1.0: self.note(f, cfg, feasible)
        return f
    def count(self, x):
        """Every candidate position counts once (repaired, rejected or trained). Under a proposal budget the run
        ends when the budget is used up."""
        if self.max_cands is not None and self.cands >= self.max_cands: raise OutOfTime
        self.cands += 1; ok = is_feasible(x); self.infeasible += int(not ok); return ok

def run_until_budget(fn):
    """Run fn() until the wall-clock budget is spent (OutOfTime); returns normally either way."""
    try: fn()
    except OutOfTime: pass

# ------------------------------------------------------------------ baselines on the same encoding
def random_search(P, rng, W):
    ev = Tracker(P, W)
    def loop():
        while ev.left():
            x = rng.random(D); ev.count(x); x, _ = project(x); ev.eval(decode(x))
    run_until_budget(loop); return ev

def tpe(P, rng, W, n_startup=10, gamma=0.25, n_cand=24):
    """Tree-structured Parzen Estimator with independent per-dimension Parzen windows (from scratch)."""
    ev = Tracker(P, W); X, F = [], []
    def kde_logpdf(c, pts):
        m = len(pts); bw = max(0.03, 0.25*m**-0.2)
        dens = np.exp(-0.5*((c[:, :, None]-pts.T[None])/bw)**2)/(bw*np.sqrt(2*np.pi))
        return np.log((1.0 + dens.sum(2))/(m+1) + 1e-12)
    def loop():
        while ev.left():
            if len(F) < n_startup: x = rng.random(D)
            else:
                Fa = np.array(F); order = np.argsort(Fa); ng = max(2, int(np.ceil(gamma*len(F))))
                Xa = np.array(X); good, bad = Xa[order[:ng]], Xa[order[ng:]]
                m = len(good); bw = max(0.03, 0.25*m**-0.2)
                comp = rng.integers(0, m+1, (n_cand, D)); mu = np.vstack([good, np.full((1, D), 0.5)])[np.minimum(comp, m), np.arange(D)]
                c = np.where(comp == m, rng.random((n_cand, D)), np.clip(mu + rng.normal(0, bw, (n_cand, D)), 0, 1))
                sc = (kde_logpdf(c, good) - kde_logpdf(c, bad)).sum(1); x = c[sc.argmax()]
            ev.count(x); x, _ = project(x); f = ev.eval(decode(x)); X.append(x); F.append(f)
    run_until_budget(loop); return ev

def ga(P, rng, W, N=N_SWARM, pc=0.9, pmut=0.05, sig=0.1, k=3):
    """(mu+lambda) GA: tournament selection, uniform crossover, Gaussian mutation, projection onto Omega."""
    ev = Tracker(P, W); pop, fit = [], []
    def make(x):
        ev.count(x); return project(x)[0]
    def loop():
        nonlocal pop, fit
        for _ in range(N): x = make(rng.random(D)); f = ev.eval(decode(x)); pop.append(x); fit.append(f)
        pop, fit = np.array(pop), np.array(fit)
        while ev.left():
            kids, kf = [], []
            try:
                for _ in range(N):
                    a = min(rng.integers(0, N, k), key=lambda j: fit[j]); b = min(rng.integers(0, N, k), key=lambda j: fit[j])
                    c = np.where(rng.random(D) < 0.5, pop[a], pop[b]) if rng.random() < pc else pop[a].copy()
                    m = rng.random(D) < pmut; c = make(c + m*rng.normal(0, sig, D)); f = ev.eval(decode(c)); kids.append(c); kf.append(f)
            finally:
                if kids:
                    allp = np.vstack([pop, kids]); allf = np.concatenate([fit, kf]); idx = np.argsort(allf, kind="stable")[:N]; pop, fit = allp[idx], allf[idx]
    run_until_budget(loop); return ev

# ------------------------------------------------------------------ Repair-PSO family
def repair_pso(P, rng, W, N=N_SWARM, handling="project", vsync=True, sh=True, de=False, max_cands=None):
    """Algorithm 1 (Phase 2).
    handling: 'project'  minimum-distortion projection (Eq. 7)             -> Repair-PSO
              'heuristic' Phase-1 repair (edge reversal, greedy node removal)  -> ablation A1 / Phase-1 PSO
              'death'    infeasible candidates are discarded, never trained    -> Death-Penalty PSO
              'soft'     infeasible candidates are trained and penalised        -> Soft-Penalty PSO
    vsync: Baldwinian velocity synchronisation v <- clip(x_new - x_old) (Eq. 9); otherwise the Phase-1 rule
           (velocity kept, only components of clipped genes reset to 0).
    sh:    successive-halving rungs 0.2 -> 0.5 -> 1.0 (Eq. 10); otherwise every particle at full fidelity.
    de:    DE/current-to-pbest/1 donor for particles whose personal best stagnated (Eq. 12).
    max_cands: optional budget in candidate proposals instead of wall-clock time."""
    ev = Tracker(P, W, max_cands)

    def handle(xt, x_old, v):
        """Constraint handling of one moved candidate. Returns (position, velocity, cfg, feasible, penalty)."""
        ev.count(xt)
        if handling == "project":
            xn, _ = project(xt); feas, cfg, pen = True, decode(xn), 0.0
        elif handling == "heuristic":
            xn, vh, _ = repair_heuristic(xt, v); feas, cfg, pen = True, decode(xn), 0.0
            if not vsync: return xn, vh, cfg, feas, pen
        else:
            xn = np.clip(xt, 0, 1); feas = is_feasible(xn)
            if feas: cfg, pen = decode(xn), 0.0
            elif handling == "death": cfg, pen = None, np.inf
            else: cfg, V = soft_exec(xn); pen = MU_SOFT*V
        if vsync: vn = np.clip(xn - x_old, -VMAX, VMAX)
        else: vn = np.where((xt < 0) | (xt > 1), 0.0, v)       # Phase-1 rule
        return xn, vn, cfg, feas, pen

    def score(cfg, feas, pen, frac):
        if cfg is None: return np.inf                           # death penalty: discarded without training
        return ev.eval(cfg, frac, feasible=feas) + pen

    X = rng.random((N, D)); V = np.zeros((N, D)); fp = np.full(N, np.inf); Pb = X.copy()
    g, fg = X[0].copy(), np.inf; stag = np.zeros(N, int)

    def loop():
        nonlocal g, fg
        for i in range(N):                                      # initial swarm, full fidelity
            X[i], V[i], cfg, feas, pen = handle(X[i], X[i], V[i]); fp[i] = score(cfg, feas, pen, 1.0); Pb[i] = X[i].copy()
            if fp[i] < fg: fg, g = fp[i], X[i].copy()
        while ev.left():
            w = W_MAX - (W_MAX - W_MIN)*ev.progress()              # inertia decay over the budget (Eq. 5)
            info = []
            top = np.argsort(fp)[:max(1, int(np.ceil(DE_P*N)))]
            for i in range(N):
                x_old = X[i].copy()
                if de and stag[i] >= DE_STAG:                   # DE/current-to-pbest/1 donor + binomial crossover
                    r1, r2 = rng.choice([j for j in range(N) if j != i], 2, replace=False); pb = Pb[rng.choice(top)]
                    u = X[i] + DE_F*(pb - X[i]) + DE_F*(X[r1] - X[r2])
                    cr = rng.random(D) < DE_CR; cr[rng.integers(D)] = True
                    xt = np.where(cr, u, X[i]); v = V[i]; stag[i] = 0
                else:
                    r1, r2 = rng.random(D), rng.random(D)
                    v = np.clip(w*V[i] + C1*r1*(Pb[i]-X[i]) + C2*r2*(g-X[i]), -VMAX, VMAX)
                    xt = X[i] + v
                    if rng.random() < PM:                       # mutation (Eq. 6)
                        m = rng.random(D) < 1.0/D
                        if not m.any(): m[rng.integers(D)] = True
                        xt = xt + m*rng.normal(0, SIGM, D)
                X[i], V[i], cfg, feas, pen = handle(xt, x_old, v); info.append((cfg, feas, pen))
            # successive halving over the moved swarm (Eq. 10)
            alive = list(range(N)); s = np.full(N, np.inf)
            rungs = RUNGS if sh else (1.0,)
            for r_idx, frac in enumerate(rungs):
                for i in alive: s[i] = score(*info[i], frac)
                if frac < 1.0:
                    fin = [i for i in alive if np.isfinite(s[i])]
                    keep = int(np.ceil(N*(0.5 if r_idx == 0 else 0.25)))
                    alive = sorted(fin, key=lambda i: (s[i], i))[:keep]
            improved = set()
            for i in alive:                                     # only full-fidelity results update the bests (Eq. 11)
                if s[i] < fp[i]:
                    fp[i] = s[i]; Pb[i] = X[i].copy(); improved.add(i)
                    if s[i] < fg: fg, g = s[i], X[i].copy()
            for i in range(N): stag[i] = 0 if i in improved else stag[i] + 1
    run_until_budget(loop); return ev


# ------------------------------------------------------------------ further from-scratch baselines on the same encoding
def de_rand(P, rng, W, N=N_SWARM, F=0.5, CR=0.9):
    """DE/rand/1/bin (Storn and Price) with projection onto Omega and greedy one-to-one selection."""
    ev = Tracker(P, W); pop, fit = [], []
    def make(x):
        ev.count(x); return project(x)[0]
    def loop():
        nonlocal pop, fit
        for _ in range(N): x = make(rng.random(D)); pop.append(x); fit.append(ev.eval(decode(x)))
        pop, fit = np.array(pop), np.array(fit)
        while ev.left():
            for i in range(N):
                r1, r2, r3 = rng.choice([j for j in range(N) if j != i], 3, replace=False)
                u = pop[r1] + F*(pop[r2] - pop[r3]); cr = rng.random(D) < CR; cr[rng.integers(D)] = True
                t = make(np.where(cr, u, pop[i])); f = ev.eval(decode(t))
                if f <= fit[i]: pop[i], fit[i] = t, f
    run_until_budget(loop); return ev

def cmaes(P, rng, W, sigma0=0.3):
    """(mu/mu_w, lambda)-CMA-ES (Hansen's standard update) with projection onto Omega. The projected points
    are used in the update, as for the other repairing baselines."""
    ev = Tracker(P, W); n = D; lam = 4 + int(3*np.log(n)); mu = lam//2
    wts = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); wts /= wts.sum(); mueff = 1.0/np.sum(wts**2)
    cc = (4 + mueff/n)/(n + 4 + 2*mueff/n); cs = (mueff + 2)/(n + mueff + 5); c1 = 2/((n + 1.3)**2 + mueff)
    cmu = min(1 - c1, 2*(mueff - 2 + 1/mueff)/((n + 2)**2 + mueff)); damps = 1 + 2*max(0, np.sqrt((mueff - 1)/(n + 1)) - 1) + cs
    chin = np.sqrt(n)*(1 - 1/(4*n) + 1/(21*n*n))
    st = dict(m=np.full(n, 0.5), s=sigma0, pc=np.zeros(n), ps=np.zeros(n), B=np.eye(n), d=np.ones(n), C=np.eye(n), g=0)
    def loop():
        while ev.left():
            m, s, B, d = st["m"], st["s"], st["B"], st["d"]
            X = m + s*(rng.standard_normal((lam, n))*d) @ B.T
            Xe, F = [], []
            for x in X:
                ev.count(x); xp = project(x)[0]; Xe.append(xp); F.append(ev.eval(decode(xp)))
            Xe = np.array(Xe); idx = np.argsort(F)[:mu]; Yw = (Xe[idx] - m)/s
            y = wts @ Yw; st["m"] = m + s*y
            invsq = B @ np.diag(1/d) @ B.T; st["g"] += 1
            st["ps"] = (1 - cs)*st["ps"] + np.sqrt(cs*(2 - cs)*mueff)*(invsq @ y)
            hs = np.linalg.norm(st["ps"])/np.sqrt(1 - (1 - cs)**(2*st["g"]))/chin < 1.4 + 2/(n + 1)
            st["pc"] = (1 - cc)*st["pc"] + hs*np.sqrt(cc*(2 - cc)*mueff)*y
            C = (1 - c1 - cmu)*st["C"] + c1*(np.outer(st["pc"], st["pc"]) + (1 - hs)*cc*(2 - cc)*st["C"]) + cmu*(Yw.T*wts) @ Yw
            st["s"] = float(np.clip(s*np.exp((cs/damps)*(np.linalg.norm(st["ps"])/chin - 1)), 1e-6, 1.0))
            C = (C + C.T)/2; ev2, B = np.linalg.eigh(C); st["C"], st["B"], st["d"] = C, B, np.sqrt(np.maximum(ev2, 1e-20))
    run_until_budget(loop); return ev
