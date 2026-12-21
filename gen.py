"""Builds every table, figure and statistic of Section 4 from results.jsonl (main experiment, 1950 runs) and
phase1/results.jsonl (450 of the 810 Phase-1 runs, for the ablation of the basic swarm components):
  out/table_summary.tex summary over the five datasets: mean, std, best, gap to the best-known value, pooled p, W/T/L
  out/table_main.tex    search fitness at the wall-clock budget, mean +- std, Holm-Wilcoxon markers, W/T/L, ranks
  out/table_auc.tex     held-out test ROC-AUC, same layout
  out/table_acc.tex     held-out test accuracy, same layout
  out/table_repair.tex  constraint-handling ablation: valid pipelines, time on infeasible pipelines, time saved, p
  out/table_comp.tex    component ablation of the new operators (projection, velocity sync, halving, DE)
  out/table_basic.tex   ablation of inertia decay, boundary repair, structural repair and mutation (Phase-1 runs)
  out/fig_anytime.*         anytime convergence of the six main methods
  out/fig_abl_constraint.*  anytime convergence of the constraint-handling schemes
  out/fig_abl_components.*  anytime convergence of the new operators and the DE hybrid
  out/fig_box.*             distribution of the final fitness
  out/fig_cd.*              critical-difference diagrams          (figures: PDF for LaTeX, SVG as vector source)
  out/stats.json        the statistics behind the tables and the text
Usage: python gen.py [--results results.jsonl] [--phase1 phase1/results.jsonl] [--allow-incomplete] [--out out]"""
import argparse, json, os, platform, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, friedmanchisquare, rankdata, t as tdist
from run import MAIN, ABL, DATASETS, SEEDS, W_DEFAULT

ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results.jsonl"); ap.add_argument("--allow-incomplete", action="store_true")
ap.add_argument("--phase1", default="phase1/results.jsonl")
ap.add_argument("--out", default="out"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
R = [json.loads(l) for l in open(a.results)]
W = W_DEFAULT; ALPHA = 0.05; GRID = np.arange(0, W + 1e-9, 0.5)
DSN = {"blood_transfusion": "blood-transf.", "credit_g": "credit-g", "vehicle": "vehicle", "diabetes": "diabetes", "qsar_biodeg": "qsar-biodeg"}
DSL = {"blood_transfusion": "blood-transfusion (1464)", "credit_g": "credit-g (31)", "vehicle": "vehicle (54)", "diabetes": "diabetes (37)", "qsar_biodeg": "qsar-biodeg (1494)"}
NAME = {"RS": "Random Search", "TPE": "TPE", "GA": "GA", "SMAC": "SMAC3 (RF-BO)", "TPOT": "TPOT (graph)", "RPSO": "Repair-PSO (ours)",
        "NOPROJ": "A1: heuristic repair (Phase 1)", "NOVS": "A2: no velocity sync", "NOSH": "A3: no successive halving",
        "P1": "Phase-1 Repair-PSO", "DP": "Death-Penalty PSO", "SP": "Soft-Penalty PSO", "DE": "A4: + DE/current-to-pbest/1"}
SHORT = {"RS": "RS", "TPE": "TPE", "GA": "GA", "SMAC": "SMAC3", "TPOT": "TPOT", "RPSO": "Repair-PSO", "NOPROJ": "A1 heur.", "NOVS": "A2 no-VS",
         "NOSH": "A3 no-SH", "P1": "Phase-1", "DP": "Death-P.", "SP": "Soft-P.", "DE": "A4 +DE"}
COL = {"RS": "#8c8c8c", "TPE": "#1f77b4", "GA": "#2ca02c", "SMAC": "#9467bd", "TPOT": "#e377c2", "RPSO": "#d62728",
       "NOPROJ": "#ff7f0e", "NOVS": "#17becf", "NOSH": "#bcbd22", "P1": "#7f7f7f", "DP": "#8c564b", "SP": "#1f3b73", "DE": "#e6a100"}
DS = [d for d in DATASETS if any(r["ds"] == d for r in R)]
ALLM = MAIN + ABL

def runs(ds, m):
    rs = sorted([r for r in R if r["ds"] == ds and r["m"] == m], key=lambda r: r["seed"])
    if not a.allow_incomplete: assert len(rs) == len(SEEDS), f"{ds}/{m}: {len(rs)} runs, expected {len(SEEDS)}"
    return rs
def curve(r):
    """Best-so-far fitness on the time grid (NaN before the first completed evaluation); only t <= W counts."""
    y = np.full(len(GRID), np.nan); best = np.nan
    pts = [(t, f) for t, f in r["traj"] if t <= W]; j = 0
    for gi, g in enumerate(GRID):
        while j < len(pts) and pts[j][0] <= g: best = pts[j][1] if np.isnan(best) else min(best, pts[j][1]); j += 1
        y[gi] = best
    return y
def final(r):
    c = [f for t, f in r["traj"] if t <= W]; return min(c) if c else np.nan
def arr(ds, m, key):
    rs = runs(ds, m)
    if key == "final": return np.array([final(r) for r in rs])
    return np.array([r.get(key, np.nan) if r.get(key) is not None else np.nan for r in rs], float)
def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0; n = len(ps)
    for k, i in enumerate(o): run = max(run, (n - k)*ps[i]); adj[i] = min(1, run)
    return adj
def pw(x, y):
    """Two-sided Wilcoxon signed-rank test, runs paired by seed index (NaN pairs dropped)."""
    ok = ~(np.isnan(x) | np.isnan(y)); x, y = x[ok], y[ok]
    if len(x) < 5 or np.all(x == y): return 1.0
    return float(wilcoxon(x, y).pvalue)
def fp(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}"
def mark(ref, b, ph, lower_better):
    """'+' : Repair-PSO significantly better than the method (Holm-corrected Wilcoxon, p < 0.05); '-' : significantly worse; '=' : no significant difference."""
    if ph >= ALPHA: return "="
    better = np.nanmean(ref) < np.nanmean(b) if lower_better else np.nanmean(ref) > np.nanmean(b)
    return "+" if better else "-"
SYM = {"+": "$^{+}$", "-": "$^{-}$", "=": "$^{=}$"}
stats = {"W": W, "datasets": DS, "n_runs": len(R)}

# ------------------------------------------------------------------ pairwise tests against Repair-PSO
def compare(ds, methods, key, lower_better):
    ref = arr(ds, "RPSO", key); ps = [pw(ref, arr(ds, m, key)) for m in methods]; ph = holm(ps)
    return {m: dict(p=ps[i], ph=ph[i], mark=mark(ref, arr(ds, m, key), ph[i], lower_better),
                    wins=int(np.nansum(ref < arr(ds, m, key)) if lower_better else np.nansum(ref > arr(ds, m, key))),
                    losses=int(np.nansum(ref > arr(ds, m, key)) if lower_better else np.nansum(ref < arr(ds, m, key))))
            for i, m in enumerate(methods)}

# ------------------------------------------------------------------ Friedman + Nemenyi over (dataset, seed) blocks
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
def friedman(methods, key, lower_better):
    blocks = []
    for ds in DS:
        M = np.column_stack([arr(ds, m, key) for m in methods])
        M = M[~np.isnan(M).any(1)]; blocks.append(M)
    M = np.vstack(blocks); N, k = M.shape
    rk = rankdata(M if lower_better else -M, axis=1); avg = rk.mean(0)
    chi, p = friedmanchisquare(*M.T); cd = Q05[k]*np.sqrt(k*(k+1)/(6*N))
    per_ds = {}
    for ds, B in zip(DS, blocks): per_ds[ds] = dict(zip(methods, rankdata(B if lower_better else -B, axis=1).mean(0).round(3)))
    return dict(avg_rank=dict(zip(methods, avg)), chi2=chi, p=p, N=N, k=k, cd=cd, per_ds=per_ds)

stats["friedman"] = {key: friedman(MAIN, key, lb) for key, lb in (("final", True), ("test_auc", False), ("test_acc", False))}
stats["friedman_abl"] = friedman(["RPSO"] + ABL, "final", True)

# ------------------------------------------------------------------ Table: search fitness at W (main comparison)
def main_table(key, lower_better, fmt, fn, caption_metric):
    rows = []; wtl = {m: [0, 0, 0] for m in MAIN if m != "RPSO"}; st = {}
    for ds in DS:
        cmp = compare(ds, [m for m in MAIN if m != "RPSO"], key, lower_better); st[ds] = cmp
        for m, c in cmp.items(): wtl[m][{"+": 0, "=": 1, "-": 2}[c["mark"]]] += 1
    means = {ds: {m: np.nanmean(arr(ds, m, key)) for m in MAIN} for ds in DS}
    fr = stats["friedman"][key]
    head = "Method & " + " & ".join(DSN[d] for d in DS) + " & Avg.\\ rank & W/T/L \\\\"
    for m in MAIN:
        cells = []
        for ds in DS:
            x = arr(ds, m, key); best = (min if lower_better else max)(means[ds].values())
            s = f"{np.nanmean(x):{fmt}}$\\pm${np.nanstd(x, ddof=1):{fmt}}"
            if np.isclose(np.nanmean(x), best): s = "\\textbf{" + s + "}"
            cells.append(s + ("" if m == "RPSO" else SYM[st[ds][m]["mark"]]))
        w = "--" if m == "RPSO" else f"{wtl[m][0]}/{wtl[m][1]}/{wtl[m][2]}"
        nm = "\\textbf{" + NAME[m] + "}" if m == "RPSO" else NAME[m]
        rows.append(f"{nm} & " + " & ".join(cells) + f" & {fr['avg_rank'][m]:.2f} & {w} \\\\")
    tex = ["\\begin{tabular}{l" + "c"*len(DS) + "cc}", "\\toprule", head, "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"]
    open(f"{a.out}/{fn}", "w").write("\n".join(tex) + "\n")
    return dict(tests=st, wtl=wtl, means=means)

stats["main_fitness"] = main_table("final", True, ".4f", "table_main.tex", "fitness")
stats["main_auc"] = main_table("test_auc", False, ".4f", "table_auc.tex", "test ROC-AUC")
stats["main_acc"] = main_table("test_acc", False, ".3f", "table_acc.tex", "test accuracy")

# descriptive numbers per method and dataset
stats["describe"] = {ds: {m: dict(final=np.nanmean(arr(ds, m, "final")), sd=np.nanstd(arr(ds, m, "final"), ddof=1),
                                  auc=np.nanmean(arr(ds, m, "test_auc")), acc=np.nanmean(arr(ds, m, "test_acc")),
                                  bacc=np.nanmean(arr(ds, m, "test_bacc")), n_full=np.nanmean(arr(ds, m, "n_full")),
                                  n_low=np.nanmean(arr(ds, m, "n_low")), cands=np.nanmean(arr(ds, m, "cands")),
                                  infeasible_pct=100*np.nanmean(arr(ds, m, "infeasible")/np.maximum(arr(ds, m, "cands"), 1)),
                                  wall=np.nanmean(arr(ds, m, "wall")), elapsed=np.nanmean(arr(ds, m, "elapsed")))
                          for m in ALLM} for ds in DS}

# ------------------------------------------------------------------ anytime helpers
def mean_curve(ds, m):
    C = np.array([curve(r) for r in runs(ds, m)]); ok = ~np.isnan(C).any(0)
    mu = np.where(ok, np.nanmean(C, 0), np.nan); n = C.shape[0]
    se = np.where(ok, np.nanstd(C, 0, ddof=1)/np.sqrt(n)*tdist.ppf(.975, n-1), np.nan)
    return mu, se
def time_to(mu, target):
    idx = np.where(mu <= target + 1e-12)[0]; return float(GRID[idx[0]]) if len(idx) else np.nan

# ------------------------------------------------------------------ Table: constraint-handling ablation
REP = ["RPSO", "NOPROJ", "DP", "SP"]
rows = []; stats["repair"] = {}
for ds in DS:
    cmp = compare(ds, ABL, "final", True); stats.setdefault("abl_tests", {})[ds] = cmp
    mu_ref, _ = mean_curve(ds, "RPSO"); ref = arr(ds, "RPSO", "final")
    rows.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{DSL[ds]}}}}} \\\\")
    for m in REP:
        f = arr(ds, m, "final"); cands = arr(ds, m, "cands"); inf = arr(ds, m, "infeasible")
        trained = arr(ds, m, "n_full") + arr(ds, m, "n_low"); tinf = arr(ds, m, "trained_infeasible")
        if m == "DP": valid = 100*np.nanmean((cands - inf)/cands)            # infeasible candidates are discarded
        elif m == "SP": valid = 100*np.nanmean((trained - tinf)/np.maximum(trained, 1))   # infeasible ones are trained
        else: valid = 100.0                                                   # every candidate is projected / repaired
        tshare = 100*np.nanmean(arr(ds, m, "t_infeasible")/np.maximum(arr(ds, m, "t_train"), 1e-9))
        t_hit = time_to(mu_ref, np.nanmean(f)); saved = 100*(1 - t_hit/W) if np.isfinite(t_hit) else np.nan
        d = 100*(np.nanmean(f) - np.nanmean(ref))/np.nanmean(ref)
        st = dict(mean=np.nanmean(f), sd=np.nanstd(f, ddof=1), valid_pct=valid, repaired_pct=100*np.nanmean(inf/cands),
                  trained=np.nanmean(trained), t_infeasible_pct=tshare, t_hit=t_hit, saved_pct=saved, delta_pct=d)
        if m != "RPSO": st.update(p=cmp[m]["p"], ph=cmp[m]["ph"], mark=cmp[m]["mark"])
        stats["repair"].setdefault(ds, {})[m] = st
        pcol = "--" if m == "RPSO" else fp(cmp[m]["ph"]) + SYM[cmp[m]["mark"]]
        dcol = "--" if m == "RPSO" else f"{d:+.1f}\\%"
        scol = "--" if m == "RPSO" else (f"{saved:.0f}\\%" if np.isfinite(saved) else "n/r")
        nm = "\\textbf{" + NAME[m] + "}" if m == "RPSO" else NAME[m]
        rows.append(f"\\quad {nm} & {np.nanmean(f):.4f}$\\pm${np.nanstd(f, ddof=1):.4f} & {dcol} & {valid:.1f} & {np.nanmean(trained):.0f} & {tshare:.1f} & {scol} & {pcol} \\\\")
    rows.append("\\midrule")
tex = ["\\begin{tabular}{@{}lccccccc@{}}", "\\toprule",
       "Variant & Mean $f\\pm$std & $\\Delta f$ & Valid (\\%) & Trained & Infeas.\\ time (\\%) & Time saved & $p_{\\text{Holm}}$ \\\\", "\\midrule"] + rows[:-1] + ["\\bottomrule", "\\end{tabular}"]
open(f"{a.out}/table_repair.tex", "w").write("\n".join(tex) + "\n")

# ------------------------------------------------------------------ Table: component ablation
COMP = ["NOPROJ", "NOVS", "NOSH", "P1", "DE"]
wtl = {m: [0, 0, 0] for m in COMP}; fa = stats["friedman_abl"]
for ds in DS:
    for m in COMP: wtl[m][{"+": 0, "=": 1, "-": 2}[stats["abl_tests"][ds][m]["mark"]]] += 1
rows = []
for m in ["RPSO"] + COMP:
    cells = []
    for ds in DS:
        f = arr(ds, m, "final"); ref = arr(ds, "RPSO", "final")
        if m == "RPSO": cells.append(f"{np.nanmean(f):.4f}")
        else: cells.append(f"{100*(np.nanmean(f)-np.nanmean(ref))/np.nanmean(ref):+.1f}\\%" + SYM[stats["abl_tests"][ds][m]["mark"]])
    w = "--" if m == "RPSO" else f"{wtl[m][0]}/{wtl[m][1]}/{wtl[m][2]}"
    nm = "\\textbf{" + NAME[m] + "}" if m == "RPSO" else NAME[m]
    rows.append(f"{nm} & " + " & ".join(cells) + f" & {fa['avg_rank'][m]:.2f} & {w} \\\\")
tex = ["\\begin{tabular}{@{}l" + "c"*len(DS) + "cc@{}}", "\\toprule",
       "Variant & " + " & ".join(DSN[d] for d in DS) + " & Avg.\\ rank$^\\ast$ & W/T/L \\\\", "\\midrule"] + rows + ["\\bottomrule", "\\end{tabular}"]
open(f"{a.out}/table_comp.tex", "w").write("\n".join(tex) + "\n")
stats["comp_wtl"] = wtl

# ------------------------------------------------------------------ figures
def save(fig, fn): fig.savefig(f"{a.out}/{fn}.pdf", bbox_inches="tight"); fig.savefig(f"{a.out}/{fn}.svg", bbox_inches="tight"); plt.close(fig)
def grid(height):
    """One panel per dataset, three per row; the unused cells of the last row are left free (legend)."""
    nr = -(-len(DS)//3); fig, axs = plt.subplots(nr, 3, figsize=(8.6, height*nr), squeeze=False); axs = axs.ravel()
    for ax in axs[len(DS):]: ax.axis("off")
    return fig, axs
def anytime(methods, fn, height=2.9):
    fig, axs = grid(height)
    for ax, ds in zip(axs, DS):
        lo, hi = np.inf, -np.inf
        for m in methods:
            mu, se = mean_curve(ds, m)
            ax.plot(GRID, mu, color=COL[m], lw=2.0 if m == "RPSO" else 1.2, label=NAME[m]); ax.fill_between(GRID, mu-se, mu+se, color=COL[m], alpha=.12)
            sel = GRID >= 10
            if np.isfinite(mu[sel]).any(): lo = min(lo, np.nanmin((mu-se)[sel])); hi = max(hi, np.nanmax((mu+se)[sel]))
        pad = 0.06*(hi-lo) if hi > lo else 1e-3
        ax.set_xlim(0, W); ax.set_ylim(lo-pad, hi+pad); ax.grid(alpha=.3); ax.tick_params(labelsize=8)
        ax.set_title(DSL[ds], fontsize=9); ax.set_xlabel("Wall-clock time (s)", fontsize=8)
    for ax in axs[:len(DS):3]: ax.set_ylabel("Best-so-far $f$ (mean, 95% CI)", fontsize=8)
    h, l = axs[0].get_legend_handles_labels()
    if len(DS) < len(axs): axs[-1].legend(h, l, fontsize=9, loc="center", frameon=False)
    else: axs[0].legend(h, l, fontsize=7)
    fig.tight_layout(); save(fig, fn)
anytime(MAIN, "fig_anytime")
anytime(["RPSO", "NOPROJ", "DP", "SP"], "fig_abl_constraint", 3.1)
anytime(["RPSO", "NOVS", "NOSH", "P1", "DE"], "fig_abl_components", 3.1)

fig, axs = grid(2.8)
for ax, ds in zip(axs, DS):
    bp = ax.boxplot([arr(ds, m, "final") for m in MAIN], patch_artist=True, widths=.55, medianprops=dict(color="k"))
    for p, m in zip(bp["boxes"], MAIN): p.set_facecolor(COL[m]); p.set_alpha(.6)
    allv = np.concatenate([arr(ds, m, "final") for m in MAIN]); q1, q3 = np.nanpercentile(allv, [25, 75])
    top = q3 + 6*(q3 - q1)                       # clip extreme outliers so the boxes stay readable; count them
    for i, m in enumerate(MAIN):
        n_out = int(np.sum(arr(ds, m, "final") > top))
        if n_out: ax.annotate(f"{n_out} above\n(max {np.nanmax(arr(ds, m, 'final')):.2f})", (i+1, top), fontsize=6, ha="center", va="top", color=COL[m])
    ax.set_ylim(top=max(top, ax.get_ylim()[0] + 1e-3) if np.nanmax(allv) > top else None)
    ax.set_xticks(range(1, len(MAIN)+1)); ax.set_xticklabels([SHORT[m] for m in MAIN], fontsize=7, rotation=35); ax.set_title(DSL[ds], fontsize=9); ax.grid(alpha=.3, axis="y"); ax.tick_params(axis="y", labelsize=8)
for ax in axs[:len(DS):3]: ax.set_ylabel(f"Fitness at $W$ = {W:.0f} s ({len(SEEDS)} runs)", fontsize=8)
fig.tight_layout(); save(fig, "fig_box")

def cd_diagram(ax, fr, title):
    """Critical-difference diagram (Demsar 2006): average ranks on an axis, methods whose ranks differ by less
    than the Nemenyi CD are joined by a bar."""
    avg = fr["avg_rank"]; k = len(avg); cd = fr["cd"]; ms = sorted(avg, key=avg.get)
    ax.set_xlim(0.5, k + 0.5); ax.set_ylim(0.3, 1.12); ax.axis("off"); y0 = 0.78
    ax.plot([1, k], [y0, y0], color="k", lw=1)
    for r in range(1, k + 1): ax.plot([r, r], [y0, y0 + 0.04], color="k", lw=1); ax.text(r, y0 + 0.07, str(r), ha="center", fontsize=8)
    ax.plot([1, 1 + cd], [0.96, 0.96], color="k", lw=2); ax.plot([1, 1], [0.94, 0.98], color="k", lw=1); ax.plot([1 + cd, 1 + cd], [0.94, 0.98], color="k", lw=1)
    ax.text(1 + cd/2, 0.985, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=8)
    half = (len(ms) + 1)//2
    for i, m in enumerate(ms):
        left = i < half; yy = y0 - 0.14 - 0.12*(i if left else len(ms) - 1 - i); xr = avg[m]
        xt = 0.6 if left else k + 0.4
        ax.plot([xr, xr, xt], [y0, yy, yy], color=COL[m], lw=1.2)
        ax.text(xt + (-0.05 if left else 0.05), yy, f"{SHORT[m]} ({xr:.2f})", ha="right" if left else "left", va="center", fontsize=8,
                fontweight="bold" if m == "RPSO" else None)
    cliques = []
    for i in range(len(ms)):
        j = max(jj for jj in range(i, len(ms)) if avg[ms[jj]] - avg[ms[i]] < cd)
        if j > i and not any(c[0] <= i and j <= c[1] for c in cliques): cliques.append((i, j))
    for n, (i, j) in enumerate(cliques):
        yb = y0 - 0.05 - 0.035*n; ax.plot([avg[ms[i]] - 0.03, avg[ms[j]] + 0.03], [yb, yb], color="k", lw=3, solid_capstyle="round")
    ax.set_title(f"{title}\nFriedman $\\chi^2$={fr['chi2']:.1f}, p={fr['p']:.1e}, N={fr['N']} blocks", fontsize=9, pad=2)
fig, axs = plt.subplots(2, 1, figsize=(6.2, 5.6))
cd_diagram(axs[0], stats["friedman"]["final"], "Search fitness at the wall-clock budget (lower is better)")
cd_diagram(axs[1], stats["friedman"]["test_auc"], "Held-out test ROC-AUC (higher is better)")
fig.tight_layout(); save(fig, "fig_cd")

# ------------------------------------------------------------------ gap to the best-known value
# f* = best fitness any method or variant reached on the dataset in any run; Gap = 100 (mean f - f*) in
# percentage points of loss. The optimum of the pipeline space is unknown, so this is not a gap to a proven optimum.
fstar = {ds: float(np.nanmin([np.nanmin(arr(ds, m, "final")) for m in ALLM])) for ds in DS}
stats["gap"] = {"f_star": fstar,
                "per_ds": {ds: {m: 100*(float(np.nanmean(arr(ds, m, "final"))) - fstar[ds]) for m in ALLM} for ds in DS}}
stats["gap"]["mean"] = {m: float(np.mean([stats["gap"]["per_ds"][ds][m] for ds in DS])) for m in ALLM}
print("Gap to best-known (pp, mean over datasets):", {m: round(v, 2) for m, v in stats["gap"]["mean"].items()})

# ------------------------------------------------------------------ Table: summary over the five datasets
# The layout of Table 2 of the assignment guidelines: mean, std, best, gap to the best-known value and a Wilcoxon
# p-value per method. Mean, Std and Best are averages over the datasets of the per-dataset mean, standard deviation
# and best run; p is the pooled Wilcoxon signed-rank test over all 150 (dataset, seed) pairs against Repair-PSO,
# Holm-corrected over the five baselines.
pool = {m: np.concatenate([arr(ds, m, "final") for ds in DS]) for m in MAIN}
others = [m for m in MAIN if m != "RPSO"]
ph_pool = dict(zip(others, holm([pw(pool["RPSO"], pool[m]) for m in others])))
stats["summary"] = {}
rows = []
for m in MAIN:
    mu = np.mean([np.nanmean(arr(ds, m, "final")) for ds in DS]); sd = np.mean([np.nanstd(arr(ds, m, "final"), ddof=1) for ds in DS])
    bs = np.mean([np.nanmin(arr(ds, m, "final")) for ds in DS]); gp = stats["gap"]["mean"][m]
    wtl = "--" if m == "RPSO" else "/".join(str(v) for v in stats["main_fitness"]["wtl"][m])
    if m == "RPSO": pcol = "reference"
    else:
        p = ph_pool[m]; mk = mark(pool["RPSO"], pool[m], p, True)
        sup = {"+": "+", "-": "-", "=": "="}[mk]
        if p < 0.001:
            mant, ex = f"{p:.1e}".split("e"); pcol = f"${mant}\\times10^{{{int(ex)}}}{{}}^{{{sup}}}$"
        else: pcol = f"{p:.3f}" + SYM[mk]
    stats["summary"][m] = dict(mean=mu, sd=sd, best=bs, gap=gp, p_holm=None if m == "RPSO" else ph_pool[m])
    name = "\\textbf{" + NAME[m] + "}" if m == "RPSO" else NAME[m]
    rows.append(f"{name} & {mu:.4f} & $\\pm${sd:.4f} & {bs:.4f} & {gp:.2f} & {pcol} & {wtl} \\\\")
with open(f"{a.out}/table_summary.tex", "w") as fh:
    fh.write("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n"
             "Method & Mean $f$ & Std & Best $f$ & Gap (pp) & Wilcoxon $p_{\\text{Holm}}$ & W/T/L \\\\\n\\midrule\n"
             + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ------------------------------------------------------------------ Table: basic swarm components (Phase-1 runs)
# Full Phase-1 method against the variants without one component: fixed budget of 100 evaluations, three datasets,
# 30 seeds. Wilcoxon signed-rank test paired by seed, Holm-corrected over the four variants on each dataset.
R1 = [json.loads(l) for l in open(a.phase1)]
DS1 = ["blood_transfusion", "credit_g", "vehicle"]
BASIC = {"V1": "V1: no inertia decay ($w=0.65$)", "V2": "V2: no boundary repair", "V3": "V3: no structural repair (reject)", "V4": "V4: no mutation"}
def arr1(ds, m):
    rs = sorted([r for r in R1 if r["ds"] == ds and r["m"] == m], key=lambda r: r["seed"])
    assert [r["seed"] for r in rs] == list(range(30)), f"{a.phase1}: {ds}/{m} incomplete"
    return np.array([r["best"] for r in rs])
stats["basic"] = {}; cells = {m: [] for m in BASIC}; full = []
for ds in DS1:
    ref = arr1(ds, "PSO"); ps = [pw(ref, arr1(ds, m)) for m in BASIC]
    stats["basic"][ds] = {"full": dict(mean=ref.mean(), sd=ref.std(ddof=1))}; full.append(f"{ref.mean():.4f} & --")
    for m, p, ph in zip(BASIC, ps, holm(ps)):
        b = arr1(ds, m); d = 100*(b.mean() - ref.mean())/ref.mean()
        stats["basic"][ds][m] = dict(mean=b.mean(), sd=b.std(ddof=1), delta_pct=d, p=p, ph=ph)
        cells[m].append(f"{b.mean():.4f} ({d:+.1f}\\%) & " + (f"\\textbf{{{fp(ph)}}}" if ph < ALPHA else fp(ph)))
tex = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
       " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{DSN[ds]}}}" for ds in DS1) + " \\\\",
       "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}",
       "Variant" + " & Mean $f$ ($\\Delta f$) & $p_{\\text{Holm}}$"*3 + " \\\\", "\\midrule",
       "Full method (Phase 1) & " + " & ".join(full) + " \\\\"]
tex += [f"{BASIC[m]} & " + " & ".join(cells[m]) + " \\\\" for m in BASIC] + ["\\bottomrule", "\\end{tabular}"]
open(f"{a.out}/table_basic.tex", "w").write("\n".join(tex) + "\n")

# ------------------------------------------------------------------ environment and report
import sklearn, scipy
stats["environment"] = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                            sklearn=sklearn.__version__, matplotlib=matplotlib.__version__)
json.dump(stats, open(f"{a.out}/stats.json", "w"), default=float, indent=1)
print("environment:", stats["environment"], "| runs:", len(R))
for key in ("final", "test_auc", "test_acc"):
    fr = stats["friedman"][key]
    print(f"\nFriedman [{key}] chi2={fr['chi2']:.2f} p={fr['p']:.2e} N={fr['N']} k={fr['k']} CD={fr['cd']:.3f} ranks:",
          {m: round(v, 2) for m, v in fr["avg_rank"].items()})
fr = stats["friedman_abl"]; print(f"\nFriedman [ablation] chi2={fr['chi2']:.2f} p={fr['p']:.2e} CD={fr['cd']:.3f} ranks:", {m: round(v, 2) for m, v in fr["avg_rank"].items()})
for key, lab in (("main_fitness", "fitness"), ("main_auc", "test AUC"), ("main_acc", "test acc")):
    print(f"\nW/T/L of Repair-PSO [{lab}]:", stats[key]["wtl"])
for ds in DS:
    print(f"\n== {ds}")
    for m in ALLM:
        v = stats["describe"][ds][m]
        extra = ""
        if m in stats["main_fitness"]["tests"][ds]: t = stats["main_fitness"]["tests"][ds][m]; extra = f" p {t['p']:.4f} pHolm {t['ph']:.4f} {t['mark']} RPSO better {t['wins']}/30"
        if m in stats["abl_tests"][ds]: t = stats["abl_tests"][ds][m]; extra = f" p {t['p']:.4f} pHolm {t['ph']:.4f} {t['mark']} RPSO better {t['wins']}/30"
        print(f"  {m:6s} f {v['final']:.4f}+-{v['sd']:.4f} AUC {v['auc']:.4f} acc {v['acc']:.3f} bacc {v['bacc']:.3f} full {v['n_full']:.0f} low {v['n_low']:.0f} "
              f"cands {v['cands']:.0f} infeas {v['infeasible_pct']:.1f}% wall {v['wall']:.1f}s{extra}")
    for m, v in stats["repair"][ds].items():
        print(f"  [repair] {m:6s} valid {v['valid_pct']:.1f}% trained {v['trained']:.0f} infeasT {v['t_infeasible_pct']:.1f}% t_hit {v['t_hit']} saved {v['saved_pct']}")
print(f"\nWrote {a.out}/table_*.tex, {a.out}/fig_*.pdf|svg, {a.out}/stats.json")
