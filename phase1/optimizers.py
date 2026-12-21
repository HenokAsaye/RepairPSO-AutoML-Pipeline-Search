"""From-scratch optimisers on the encoding of Section 2.1 (NumPy only; no metaheuristic library)."""
import numpy as np
from pipeline import D, repair, KAPPA_MAX

class Tracker:
    """Counts evaluations, keeps best-so-far history and time accounting."""
    def __init__(self, P): self.P, self.hist, self.best, self.bx = P, [], np.inf, None; self.acct = 0.0; self.repairs = 0; self.n = 0
    def __call__(self, x):
        f, dt = self.P.evaluate(x); self.acct += dt; self.n += 1
        if f < self.best: self.best, self.bx = f, x.copy()
        self.hist.append(self.best); return f

W_MAX, W_MIN, C1, C2, VMAX, PM, SIGM = 0.9, 0.4, 1.5, 1.5, 0.2, 0.1, 0.1
W_CONST = 0.65   # V1: constant inertia = midpoint of [0.4, 0.9]

def repair_pso(P, rng, N, T, dyn_inertia=True, boundary=True, structural=True, mutation=True):
    """Algorithm 1 with switches for the ablation study (4.3)."""
    ev = Tracker(P)
    def R(x, v):
        x2, v2, ch = repair(x, v, boundary=boundary, structural=structural); ev.repairs += int(ch); return x2, v2
    X = rng.random((N, D)); V = np.zeros((N, D)); fp = np.zeros(N)
    for i in range(N):
        X[i], V[i] = R(X[i], V[i]); fp[i] = ev(X[i])
    Pb = X.copy(); g = Pb[fp.argmin()].copy(); fg = fp.min()
    for t in range(1, T+1):
        w = W_MAX - (W_MAX-W_MIN)*t/T if dyn_inertia else W_CONST
        for i in range(N):
            r1, r2 = rng.random(D), rng.random(D)
            V[i] = np.clip(w*V[i] + C1*r1*(Pb[i]-X[i]) + C2*r2*(g-X[i]), -VMAX, VMAX)
            X[i], V[i] = R(X[i]+V[i], V[i])
            if mutation and rng.random() < PM:
                m = rng.random(D) < 1.0/D
                if not m.any(): m[rng.integers(D)] = True
                X[i] = X[i] + m*rng.normal(0, SIGM, D); X[i], V[i] = R(X[i], V[i])
            f = ev(X[i])
            if f < fp[i]:
                fp[i] = f; Pb[i] = X[i].copy()
                if f < fg: fg = f; g = X[i].copy()
    return ev

def random_search(P, rng, B):
    ev = Tracker(P)
    for _ in range(B):
        x, _, ch = repair(rng.random(D), np.zeros(D)); ev.repairs += int(ch); ev(x)
    return ev

def tpe(P, rng, B, n_startup=10, gamma=0.25, n_cand=24):
    """Tree-structured Parzen Estimator, independent per-dimension Parzen windows (from scratch)."""
    ev = Tracker(P); X, F = [], []
    def kde_logpdf(c, pts):                       # c: (n_cand,D); pts: (m,D); mixture incl. uniform prior
        m = len(pts); bw = max(0.03, 0.25*m**-0.2)
        dens = np.exp(-0.5*((c[:, :, None]-pts.T[None])/bw)**2)/(bw*np.sqrt(2*np.pi))
        return np.log((1.0 + dens.sum(2))/(m+1) + 1e-12)
    for it in range(B):
        if it < n_startup: x = rng.random(D)
        else:
            Fa = np.array(F); order = np.argsort(Fa); ng = max(2, int(np.ceil(gamma*len(F))))
            Xa = np.array(X); good, bad = Xa[order[:ng]], Xa[order[ng:]]
            m = len(good); bw = max(0.03, 0.25*m**-0.2)
            comp = rng.integers(0, m+1, (n_cand, D)); mu = np.vstack([good, np.full((1, D), 0.5)])[np.minimum(comp, m), np.arange(D)]
            c = np.where(comp == m, rng.random((n_cand, D)), np.clip(mu + rng.normal(0, bw, (n_cand, D)), 0, 1))
            sc = (kde_logpdf(c, good) - kde_logpdf(c, bad)).sum(1); x = c[sc.argmax()]
        x, _, ch = repair(x, np.zeros(D)); ev.repairs += int(ch); f = ev(x); X.append(x); F.append(f)
    return ev

def ga(P, rng, N, T, pc=0.9, pmut=0.05, sig=0.1, k=3):
    """(mu+lambda) GA: tournament selection, uniform crossover, Gaussian mutation, repair operator R."""
    ev = Tracker(P); pop = []; fit = []
    def make(x):
        x, _, ch = repair(x, np.zeros(D)); ev.repairs += int(ch); return x
    for _ in range(N): x = make(rng.random(D)); pop.append(x); fit.append(ev(x))
    pop = np.array(pop); fit = np.array(fit)
    for _ in range(T):
        kids = []; kf = []
        for _ in range(N):
            a = min(rng.integers(0, N, k), key=lambda j: fit[j]); b = min(rng.integers(0, N, k), key=lambda j: fit[j])
            c = np.where(rng.random(D) < 0.5, pop[a], pop[b]) if rng.random() < pc else pop[a].copy()
            m = rng.random(D) < pmut; c = np.clip(c + m*rng.normal(0, sig, D), 0, 1); c = make(c); kids.append(c); kf.append(ev(c))
        allp = np.vstack([pop, kids]); allf = np.concatenate([fit, kf]); idx = np.argsort(allf)[:N]; pop, fit = allp[idx], allf[idx]
    return ev
