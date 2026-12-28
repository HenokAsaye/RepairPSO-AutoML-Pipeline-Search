"""Tables, figures and statistics of the journal version from the run logs.
Unit of analysis: the dataset. For every (dataset, method) the mean over seeds is taken; methods are compared by
the Friedman test with the Nemenyi critical difference over datasets (Demsar 2006) and by Wilcoxon signed-rank
tests on the per-dataset means against Repair-PSO, Holm-corrected (Benavoli et al. 2016).
Inputs : journal_results/{main,w300,w900,cons}.jsonl, journal_results/scaling.json, results.jsonl (exploratory study)
Outputs: journal_paper/tables/*.tex, journal_paper/figures/*.pdf (+ .svg), journal_results/stats_journal.json
Usage  : python gen_journal.py"""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, friedmanchisquare, rankdata, studentized_range, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "journal_results"); TAB = os.path.join(HERE, "journal_paper", "tables"); FIG = os.path.join(HERE, "journal_paper", "figures")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,     # figures are drawn at their
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "figure.dpi": 150})                  # printed size (text 8-9 pt)
LAMBDA, KNODES = 0.01, 8
NAME = {"RPSO": "Repair-PSO", "RPSO_SH": "Repair-PSO + SH", "RPSO_RCV": "Repair-PSO + RCV", "DP": "Death-penalty PSO",
        "HR": "Heuristic-repair PSO", "SP": "Soft-penalty PSO", "RS": "Random search", "TPE": "TPE", "GA": "GA", "DE": "DE",
        "CMAES": "CMA-ES", "SMAC": "SMAC3 (enc.)", "SMAC_N": "SMAC3 (native)", "TPOT": "TPOT", "FLAML": "FLAML",
        "AG": "AutoGluon", "NIAAML": "NiaAML"}
ORDER = ["RPSO", "RPSO_SH", "RPSO_RCV", "DP", "RS", "TPE", "GA", "DE", "CMAES", "SMAC", "SMAC_N", "TPOT", "FLAML", "AG", "NIAAML"]
cmap = plt.get_cmap("tab20"); COL = {m: cmap(i) for i, m in enumerate(ORDER + ["HR", "SP"])}; COL["RPSO"] = "#c00000"
NO_LOSS = {"AG", "NIAAML"}          # own internal validation: search loss not comparable
NO_AUC = {"NIAAML"}                 # returns class labels only: ROC-AUC not comparable
stats = {}; log = open(os.path.join(R, "gen_journal_log.txt"), "w")
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")

def read(fn):
    p = os.path.join(R, fn)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty_like(ps); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (len(ps) - r)*ps[i])); adj[i] = run
    return adj

def fp(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}"

def table_means(runs, methods, datasets, key):
    """M[d, m] = mean over seeds of `key` (NaN where a method has no runs on a dataset)."""
    M = np.full((len(datasets), len(methods)), np.nan)
    for i, d in enumerate(datasets):
        for j, m in enumerate(methods):
            v = [r[key] for r in runs if r["ds"] == d and r["m"] == m and r.get(key) is not None and np.isfinite(r[key])]
            if v: M[i, j] = np.mean(v)
    return M

def friedman(M, methods, lower):
    ok = ~np.isnan(M).any(1); X = M[ok]; N, k = X.shape
    if N < 3 or k < 3: return None
    ranks = np.array([rankdata(x if lower else -x) for x in X]); avg = ranks.mean(0)
    chi2, p = friedmanchisquare(*X.T)
    cd = float(studentized_range.ppf(0.95, k, np.inf)/np.sqrt(2)*np.sqrt(k*(k + 1)/(6*N)))
    return dict(avg_rank=dict(zip(methods, map(float, avg))), chi2=float(chi2), p=float(p), cd=cd, N=int(N), k=int(k))

def versus(M, methods, ref, lower, tol):
    """Per-dataset wins/ties/losses of `ref` and Wilcoxon signed-rank on the dataset means, Holm-corrected."""
    j0 = methods.index(ref); out = {}; ps = []
    others = [m for m in methods if m != ref]
    for m in others:
        j = methods.index(m); ok = ~np.isnan(M[:, j0]) & ~np.isnan(M[:, j]); d = M[ok, j0] - M[ok, j]
        if not lower: d = -d
        w = int((d < -tol).sum()); l = int((d > tol).sum()); t = int(ok.sum()) - w - l
        p = float(wilcoxon(M[ok, j0], M[ok, j]).pvalue) if ok.sum() >= 5 and np.any(np.abs(d) > 0) else 1.0
        out[m] = dict(w=w, t=t, l=l, p=p, n=int(ok.sum())); ps.append(p)
    for m, ph in zip(others, holm(ps)): out[m]["p_holm"] = float(ph)
    return out

def save(fig, fn):
    fig.savefig(os.path.join(FIG, fn + ".pdf"), bbox_inches="tight"); fig.savefig(os.path.join(FIG, fn + ".svg"), bbox_inches="tight"); plt.close(fig)

def cd_diagram(ax, fr, title):
    """Critical-difference diagram (Demsar 2006): average ranks, CD bar, and thick bars joining methods whose
    ranks differ by less than the CD (maximal groups)."""
    avg = fr["avg_rank"]; k = len(avg); cd = fr["cd"]; ms = sorted(avg, key=avg.get); half = (k + 1)//2
    cl = []
    for i in range(k):
        j = max(jj for jj in range(i, k) if avg[ms[jj]] - avg[ms[i]] < cd)
        if j > i and not any(c[0] <= i and j <= c[1] for c in cl): cl.append((i, j))
    y0 = 0.0; step = 0.42; gap = 0.18; top = 0.25 + gap*len(cl)
    nrow = max(half, k - half)
    ax.set_xlim(0.2, k + 0.8); ax.set_ylim(-(top + step*nrow + 0.3), 1.3); ax.axis("off")
    ax.plot([1, k], [y0, y0], color="k", lw=1)
    for r in range(1, k + 1): ax.plot([r, r], [y0, y0 + 0.12], color="k", lw=1); ax.text(r, y0 + 0.2, str(r), ha="center", fontsize=8)
    ax.plot([1, 1 + cd], [0.85, 0.85], color="k", lw=2)
    for x in (1, 1 + cd): ax.plot([x, x], [0.78, 0.92], color="k", lw=1)
    ax.text(1 + cd/2, 0.95, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=8)
    for n, (i, j) in enumerate(cl):
        yb = y0 - 0.2 - gap*n; ax.plot([avg[ms[i]] - 0.06, avg[ms[j]] + 0.06], [yb, yb], color="0.15", lw=3.5, solid_capstyle="round", zorder=4)
    for i, m in enumerate(ms):
        left = i < half; yy = -top - step*(i if left else k - 1 - i); xr = avg[m]; xt = 0.4 if left else k + 0.6
        ax.plot([xr, xr, xt], [y0, yy, yy], color="#c00000" if m == "RPSO" else "0.45", lw=1.6 if m == "RPSO" else 1.0)
        ax.text(xt + (-0.08 if left else 0.08), yy, NAME[m], ha="right" if left else "left", va="center",       # ranks: Table 7
                fontsize=8, fontweight="bold" if m == "RPSO" else None, color="#c00000" if m == "RPSO" else "k")
    ax.set_title(f"{title}\nFriedman $\\chi^2$ = {fr['chi2']:.1f}, p = {fr['p']:.1e}, N = {fr['N']} datasets", fontsize=9)

def tex(fn, s): open(os.path.join(TAB, fn), "w").write(s)
def val_auc(r):
    """Validation ROC-AUC of the returned pipeline: 1 - loss, with the size penalty of our fitness removed
    (TPOT and FLAML report 1 - ROC-AUC directly)."""
    if not np.isfinite(r.get("best", np.nan)): return np.nan
    return 1 - r["best"] + (LAMBDA*r["pipe"]["nodes"]/KNODES if "pipe" in r else 0.0)

# ================================================================== confirmatory study, W = 60 s
main = [r for r in read("main.jsonl") if r["seed"] < 4]          # 4 seeds (6 pilot runs with seed 4 are not used)

def no_pipeline(runs):
    """A run of our methods that completed no evaluation (best = inf) returned no pipeline: it is scored like a failed
    TPOT run, i.e. validation loss 1 and the test scores of a class-prior predictor (ROC-AUC 0.5, balanced accuracy
    1/classes). Returns the number of such runs."""
    n = 0
    for r in runs:
        if r["m"] not in NO_LOSS and not np.isfinite(r.get("best", np.nan)):
            r["best"] = 1.0; r["test_auc"] = 0.5; r["test_bacc"] = 1.0/NCLS[r["ds"]]; r["failed"] = True; n += 1
    return n
NCLS = {}
for d in ["climate", "wdbc", "ilpd", "credit_approval", "blood_transfusion", "diabetes", "vehicle", "credit_g", "qsar_biodeg",
          "banknote", "pc4", "kc1", "segment", "ozone", "spambase", "churn", "phoneme", "phishing", "bank_marketing", "electricity", "adult"]:
    NCLS[d] = int(json.loads(str(np.load(os.path.join(HERE, "openml_cache", "encoded", d + ".npz"), allow_pickle=True)["info"]))["classes"])
stats["no_pipeline_main"] = no_pipeline(main)
stats["failed_main"] = {m: sum(1 for r in main if r["m"] == m and r.get("failed")) for m in sorted({r["m"] for r in main})}
say("runs without a pipeline (scored as failures):", {m: v for m, v in stats["failed_main"].items() if v})
DS = [d for d in ["climate", "wdbc", "ilpd", "credit_approval", "blood_transfusion", "diabetes", "vehicle", "credit_g", "qsar_biodeg",
                  "banknote", "pc4", "kc1", "segment", "ozone", "spambase", "churn", "phoneme", "phishing", "bank_marketing",
                  "electricity", "adult"] if any(r["ds"] == d for r in main)]
M_ALL = [m for m in ORDER if any(r["m"] == m for r in main)]
say(f"main: {len(main)} runs, {len(DS)} datasets, methods {M_ALL}")
for r in main:
    r["val_auc"] = val_auc(r) if r["m"] not in NO_LOSS else np.nan
    r["vloss"] = 1 - r["val_auc"]           # validation loss 1 - ROC-AUC without the size penalty: same quantity for all methods
mL = [m for m in M_ALL if m not in NO_LOSS | {"RPSO_RCV"}]   # RCV is scored on other folds: excluded from the loss comparison
mA = [m for m in M_ALL if m not in NO_AUC]
L = table_means(main, mL, DS, "vloss"); A = table_means(main, mA, DS, "test_auc"); B = table_means(main, M_ALL, DS, "test_bacc")
fr = {"loss": friedman(L, mL, True), "auc": friedman(A, mA, False), "bacc": friedman(B, M_ALL, False)}
vs = {"loss": versus(L, mL, "RPSO", True, 1e-4), "auc": versus(A, mA, "RPSO", False, 1e-4), "bacc": versus(B, M_ALL, "RPSO", False, 1e-4)}
stats["main"] = dict(datasets=DS, friedman=fr, versus=vs, n_runs=len(main))
# sensitivity of the TPOT gap: the same comparison without the TPOT runs that returned no pipeline (scored 0.5)
A_ok = table_means([r for r in main if not (r["m"] == "TPOT" and r.get("failed"))], mA, DS, "test_auc")
stats["main"]["tpot_without_failures"] = dict(mean_auc=float(np.nanmean(A_ok[:, mA.index("TPOT")])),
                                              versus=versus(A_ok, mA, "RPSO", False, 1e-4)["TPOT"])
say("TPOT without failed runs:", stats["main"]["tpot_without_failures"])
# size groups: the ten smallest datasets (<= 1372 rows) and the four with more than 10,000 rows
GROUPS = {"small10": ["climate", "wdbc", "ilpd", "credit_approval", "blood_transfusion", "diabetes", "vehicle", "credit_g", "qsar_biodeg", "banknote"],
          "large4": ["phishing", "bank_marketing", "electricity", "adult"]}
stats["size_groups"] = {}
for g, dl in GROUPS.items():
    idx = [DS.index(d) for d in dl if d in DS]
    stats["size_groups"][g] = dict(mean_auc={m: float(np.nanmean(A[idx, mA.index(m)])) for m in mA},
                                   median_evals={m: float(np.median([r["n_full"] for r in main if r["m"] == m and r["ds"] in dl])) for m in M_ALL})
    say(f"size group {g}: mean test AUC", {m: round(v, 4) for m, v in sorted(stats['size_groups'][g]['mean_auc'].items(), key=lambda t: -t[1])})
# robustness: the 16 datasets that were not part of the exploratory study
EXPL5 = {"blood_transfusion", "credit_g", "vehicle", "diabetes", "qsar_biodeg"}
new16 = [i for i, d in enumerate(DS) if d not in EXPL5]
if len(new16) >= 5:
    stats["main_new16"] = dict(n=len(new16),
        friedman={"loss": friedman(L[new16], mL, True), "auc": friedman(A[new16], mA, False), "bacc": friedman(B[new16], M_ALL, False)},
        versus={"loss": versus(L[new16], mL, "RPSO", True, 1e-4), "auc": versus(A[new16], mA, "RPSO", False, 1e-4),
                "bacc": versus(B[new16], M_ALL, "RPSO", False, 1e-4)})
    f16 = stats["main_new16"]["friedman"]
    for k in ("loss", "auc"):
        if f16[k]: say(f"new16 Friedman {k}: p={f16[k]['p']:.2e} CD={f16[k]['cd']:.2f}", {m: round(v, 2) for m, v in sorted(f16[k]['avg_rank'].items(), key=lambda t: t[1])})
for k, f in fr.items():
    if f: say(f"main Friedman {k}: chi2={f['chi2']:.1f} p={f['p']:.2e} CD={f['cd']:.2f} N={f['N']} ranks",
              {m: round(v, 2) for m, v in sorted(f['avg_rank'].items(), key=lambda t: t[1])})

if fr["loss"] and fr["auc"]:
    fig, axs = plt.subplots(2, 1, figsize=(5.0, 5.0))
    cd_diagram(axs[0], fr["loss"], "Validation (search) loss at W = 60 s, lower rank is better")
    cd_diagram(axs[1], fr["auc"], "Held-out test ROC-AUC at W = 60 s, lower rank is better")
    fig.tight_layout(); save(fig, "fig_cd_main")

# summary table
rows = []
meanA = {m: np.nanmean(A[:, mA.index(m)]) for m in mA}; meanB = {m: np.nanmean(B[:, M_ALL.index(m)]) for m in M_ALL}
nfull = {m: np.mean([r["n_full"] for r in main if r["m"] == m]) for m in M_ALL}
for m in M_ALL:
    rl = f"{fr['loss']['avg_rank'][m]:.2f}" if fr["loss"] and m in mL else "--"
    ra = f"{fr['auc']['avg_rank'][m]:.2f}" if fr["auc"] and m in mA else "--"
    ma = f"{meanA[m]:.4f}" if m in mA else "--"
    def wtl(key, lst):
        if m == "RPSO" or m not in lst: return "--", "--"
        v = vs[key][m]; return f"{v['w']}/{v['t']}/{v['l']}", fp(v["p_holm"])
    wl, pl = wtl("loss", mL); wa, pa = wtl("auc", mA); wb, pb = wtl("bacc", M_ALL)
    nm = f"\\textbf{{{NAME[m]}}}" if m == "RPSO" else NAME[m]
    rows.append(f"{nm} & {rl} & {wl} & {pl} & {ra} & {ma} & {wa} & {pa} & {meanB[m]:.4f} & {pb} & {nfull[m]:.0f} \\\\")
tex("table_main.tex", "\n".join([
    "\\begin{tabular}{@{}lrrrrrrrrrr@{}}", "\\toprule",
    " & \\multicolumn{3}{c}{Validation loss} & \\multicolumn{4}{c}{Test ROC-AUC} & \\multicolumn{2}{c}{Test bal.\\ acc.} & \\\\",
    "\\cmidrule(lr){2-4}\\cmidrule(lr){5-8}\\cmidrule(lr){9-10}",
    "Method & Rank & W/T/L & $p_{\\mathrm{Holm}}$ & Rank & Mean & W/T/L & $p_{\\mathrm{Holm}}$ & Mean & $p_{\\mathrm{Holm}}$ & Evals \\\\", "\\midrule",
    *rows, "\\bottomrule", "\\end{tabular}"]))

# per-dataset appendix tables
def per_ds_table(M, methods, fn, fmt, lower):
    head = " & ".join(NAME[m].replace("Repair-PSO", "R-PSO").replace(" (encoding)", " (enc.)") for m in methods)
    lines = ["\\begin{tabular}{@{}l" + "r"*len(methods) + "@{}}", "\\toprule", f"Dataset & {head} \\\\", "\\midrule"]
    for i, d in enumerate(DS):
        row = M[i]; best = np.nanmin(row) if lower else np.nanmax(row)
        cells = [("--" if np.isnan(v) else (f"\\textbf{{{fmt.format(v)}}}" if np.isclose(v, best) else fmt.format(v))) for v in row]
        lines.append(d.replace("_", "-") + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]; tex(fn, "\n".join(lines))
per_ds_table(A, mA, "table_auc_per_dataset.tex", "{:.3f}", False)
per_ds_table(L, mL, "table_loss_per_dataset.tex", "{:.3f}", True)

# selection bias: optimism = validation AUC - test AUC
# only runs whose returned pipeline was validated without a time-out (best < 1): a timed-out pipeline has no validation AUC
opt = {m: np.nanmean([r["val_auc"] - r["test_auc"] for r in main if r["m"] == m and r["best"] < 1]) for m in mL}
rho = spearmanr([nfull[m] for m in mL], [opt[m] for m in mL]) if len(mL) > 3 else None
O = np.full((len(DS), 2), np.nan)
for i, d in enumerate(DS):
    for j, m in enumerate(("RPSO", "RPSO_RCV")):
        v = [r["val_auc"] - r["test_auc"] for r in main if r["ds"] == d and r["m"] == m and r["best"] < 1]
        if v: O[i, j] = np.mean(v)
okO = ~np.isnan(O).any(1)
p_opt = float(wilcoxon(O[okO, 0], O[okO, 1]).pvalue) if okO.sum() >= 5 else float("nan")
stats["selection_bias"] = dict(optimism=opt, spearman_evals_optimism=(float(rho.correlation), float(rho.pvalue)) if rho else None,
                               rpso_vs_rcv=dict(rpso=float(np.nanmean(O[:, 0])), rcv=float(np.nanmean(O[:, 1])), p=p_opt, n=int(okO.sum())))
say("optimism (val AUC - test AUC):", {m: round(v, 4) for m, v in opt.items()}, "spearman with evals:", stats["selection_bias"]["spearman_evals_optimism"],
    "RPSO vs RCV:", stats["selection_bias"]["rpso_vs_rcv"])
if len(mL) > 3:
    order = sorted(mL, key=lambda m: opt[m]); fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.barh(range(len(order)), [100*opt[m] for m in order], color=["#c00000" if m == "RPSO" else "0.6" for m in order])
    ax.set_yticks(range(len(order))); ax.set_yticklabels([f"{NAME[m]} ({nfull[m]:.0f})" for m in order], fontsize=8)
    ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("Optimism: validation AUC $-$ test AUC (percentage points)")
    ax.grid(alpha=0.3, axis="x"); fig.tight_layout(); save(fig, "fig_optimism")

# anytime: average rank over time of the dataset-mean best-so-far curves (comparable methods)
grid = np.linspace(1, 60, 60); mT = [m for m in mL if m not in ("RPSO_RCV",)]
def curve(r):
    c = np.full(len(grid), np.nan); tr = r.get("traj") or []
    for t, f in tr:
        c[grid >= t] = f
    return c
if mT:
    RK = np.full((len(DS), len(mT), len(grid)), np.nan)
    for i, d in enumerate(DS):
        C = np.array([np.nanmean(np.array([curve(r) for r in main if r["ds"] == d and r["m"] == m]), 0)
                      if any(r["ds"] == d and r["m"] == m for r in main) else np.full(len(grid), np.nan) for m in mT])
        for t in range(len(grid)):
            col = np.where(np.isnan(C[:, t]), np.inf, C[:, t]); RK[i, :, t] = rankdata(col)
    avgRK = np.nanmean(RK, 0)
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    STY = {"RPSO": ("#c00000", "-", 2.6), "GA": ("#1f77b4", "--", 1.5), "TPE": ("#2ca02c", "-.", 1.5), "CMAES": ("#9467bd", ":", 2.0),
           "DE": ("#8c564b", "--", 1.5), "RS": ("0.55", "-", 1.3), "SMAC": ("#17becf", "-.", 1.5), "SMAC_N": ("#ff7f0e", "-", 1.5),
           "TPOT": ("#7f7f7f", ":", 2.0), "FLAML": ("#e377c2", "-", 1.8)}
    for j, m in enumerate(mT):
        if m not in STY: continue                         # variants of Repair-PSO are left out for readability (see Table 4)
        c, ls, lw = STY[m]; ax.plot(grid, avgRK[j], color=c, ls=ls, lw=lw, label=NAME[m])
    ax.set_xlabel("Wall-clock time (s)"); ax.set_ylabel("Average rank of best-so-far loss\n(over datasets; lower is better)")
    ax.set_xlim(1, 60); ax.grid(alpha=0.3); ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    save(fig, "fig_anytime_main")

# ================================================================== longer budgets
bud = {"W60": main, "W300": [r for r in read("w300.jsonl") if r["seed"] < 1], "W900": [r for r in read("w900.jsonl") if r["seed"] < 1]}
for k in ("W300", "W900"): stats[f"no_pipeline_{k}"] = no_pipeline(bud[k])
mB = ["RPSO", "GA", "SMAC_N", "TPOT", "FLAML", "AG"]; stats["budgets"] = {}
lines = ["\\begin{tabular}{@{}l" + "rr"*3 + "@{}}", "\\toprule", " & \\multicolumn{2}{c}{60 s} & \\multicolumn{2}{c}{300 s} & \\multicolumn{2}{c}{900 s} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}", "Method & Rank & AUC & Rank & AUC & Rank & AUC \\\\", "\\midrule"]
cells = {m: [] for m in mB}
for b, runs in bud.items():
    if not runs: [cells[m].extend(["--", "--"]) for m in mB]; continue
    dsb = sorted({r["ds"] for r in runs}) if b != "W60" else sorted({r["ds"] for r in bud["W300"]}) or DS
    mm = [m for m in mB if any(r["m"] == m for r in runs) and (b != "W900" or m in ("RPSO", "SMAC_N", "FLAML", "AG"))]
    Mb = table_means(runs, mm, dsb, "test_auc"); f = friedman(Mb, mm, False)
    gs = {g: [dsb.index(d) for d in dl if d in dsb] for g, dl in GROUPS.items()}
    stats["budgets"][b] = dict(friedman=f, datasets=dsb, mean_auc={m: float(np.nanmean(Mb[:, mm.index(m)])) for m in mm},
                               group_auc={g: {m: float(np.nanmean(Mb[ix, mm.index(m)])) for m in mm} for g, ix in gs.items() if ix},
                               median_evals={m: float(np.median([r["n_full"] for r in runs if r["m"] == m and r["ds"] in dsb])) for m in mm},
                               versus=versus(Mb, mm, "RPSO", False, 1e-4) if len(dsb) >= 5 and "RPSO" in mm else None)
    for m in mB:
        if m in mm: cells[m] += [f"{f['avg_rank'][m]:.2f}" if f else "--", f"{np.nanmean(Mb[:, mm.index(m)]):.4f}"]
        else: cells[m] += ["--", "--"]
    if f: say(f"budget {b}: N={f['N']} k={f['k']} p={f['p']:.3g} CD={f['cd']:.2f}", {m: round(v, 2) for m, v in f["avg_rank"].items()})
for m in mB: lines.append(f"{NAME[m]} & " + " & ".join(cells[m]) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]; tex("table_budgets.tex", "\n".join(lines))

# ================================================================== constraint study
cons = [r for r in read("cons.jsonl") if r["seed"] < 6]; stats["cons"] = {}; stats["no_pipeline_cons"] = no_pipeline(cons)
CNAME = {"RPSO": "Repair-PSO", "HR": "Heuristic repair", "DP": "Death penalty", "SP": "Soft penalty"}
VAR = ["RPSO", "HR", "DP", "SP"]; SETS = [("B200", "B200"), ("B200T", "B200T"), ("W60T", "W60T")]
lines = ["\\begin{tabular}{@{}llrrrrrrr@{}}", "\\toprule",
         "Setting & Variant & Infeasible & Trained & Wasted & Median & W/T/L & $p_{\\mathrm{Holm}}$ & Test AUC \\\\",
         " & & proposals & pipelines & time & $100\\,\\Delta f$ & & & \\\\", "\\midrule"]
for s, label in SETS:
    rs = [r for r in cons if r["setting"] == s]
    if not rs: continue
    dsc = sorted({r["ds"] for r in rs}); Mc = table_means(rs, VAR, dsc, "best"); Ac = table_means(rs, VAR, dsc, "test_auc")
    v = versus(Mc, VAR, "RPSO", True, 1e-4); f = friedman(Mc, VAR, True)
    stats["cons"][s] = dict(friedman=f, versus=v, datasets=dsc, versus_auc=versus(Ac, VAR, "RPSO", False, 1e-4), friedman_auc=friedman(Ac, VAR, False))
    for j, m in enumerate(VAR):
        rm = [r for r in rs if r["m"] == m]
        if not rm: continue
        inf = 100*np.mean([r["infeasible"]/max(1, r["cands"]) for r in rm])
        trained = np.mean([r["n_full"] for r in rm])
        wasted = 100*np.nanmean([r["t_infeasible"]/r["t_train"] if r["t_train"] > 0 else 0 for r in rm])
        dfm = 100*np.nanmedian(Mc[:, j] - Mc[:, 0])   # median over datasets of the fitness difference, in units of 0.01
        stats["cons"][s][m] = dict(infeasible_pct=float(inf), trained=float(trained), wasted_pct=float(wasted), delta_pct=float(dfm),
                                   test_auc=float(np.nanmean(Ac[:, j])))
        w = "--" if m == "RPSO" else f"{v[m]['l']}/{v[m]['t']}/{v[m]['w']}"; p = "--" if m == "RPSO" else fp(v[m]["p_holm"])
        lines.append(f"{label if j == 0 else ''} & {CNAME[m]} & {inf:.0f}\\% & {trained:.0f} & {wasted:.0f}\\% & "
                     f"{'--' if m == 'RPSO' else f'{dfm:+.2f}'} & {w} & {p} & {np.nanmean(Ac[:, j]):.4f} \\\\")
    lines.append("\\midrule")
    say(f"cons {s}:", {m: (round(stats['cons'][s][m]['delta_pct'], 2), round(v[m]['p_holm'], 3) if m != 'RPSO' else None) for m in VAR if m in stats['cons'][s]})
if lines[-1] == "\\midrule": lines[-1] = "\\bottomrule"
lines.append("\\end{tabular}"); tex("table_cons.tex", "\n".join(lines))
if stats["cons"]:
    fig, axs = plt.subplots(1, len(stats["cons"]), figsize=(5.3, 2.9), sharey=False)
    axs = np.atleast_1d(axs)
    for ax, (s, label) in zip(axs, [x for x in SETS if x[0] in stats["cons"]]):
        rs = [r for r in cons if r["setting"] == s]; dsc = stats["cons"][s]["datasets"]; Mc = table_means(rs, VAR, dsc, "best")
        rel = 100*(Mc - Mc[:, [0]])                  # fitness difference to Repair-PSO, x100
        for j, m in enumerate(VAR[1:], 1):
            ax.scatter(np.full(len(dsc), j) + np.linspace(-0.15, 0.15, len(dsc)), rel[:, j], color=COL[m], s=18, alpha=0.8)
            ax.plot([j - 0.25, j + 0.25], [np.nanmedian(rel[:, j])]*2, color="k", lw=2)
        ax.axhline(0, color=COL["RPSO"], lw=1.5, ls="--"); ax.set_xticks(range(1, 4)); ax.set_xticklabels(["Heuristic repair", "Death penalty", "Soft penalty"], fontsize=8, rotation=30, ha="right", rotation_mode="anchor")
        ax.set_title({"B200": r"200 proposals, $\kappa_{\max}=10$", "B200T": r"200 proposals, $\kappa_{\max}=6$", "W60T": r"60 s, $\kappa_{\max}=6$"}[s], fontsize=8.5)
        ax.grid(alpha=0.3, axis="y")
    axs[0].set_ylabel("Fitness minus Repair-PSO ($\\times 100$)\n(positive = worse than Repair-PSO)")
    fig.tight_layout(); save(fig, "fig_cons")

# ================================================================== scaling
sp = os.path.join(R, "scaling.json")
if os.path.exists(sp):
    sc = json.load(open(sp)); stats["scaling"] = sc
    Ks = [8, 10, 12, 14, 16]
    fig, axs = plt.subplots(1, 2, figsize=(5.3, 3.1))
    for ax, pre, title in zip(axs, ("budget", "acyclic_only"), ("With resource limit $\\kappa_{\\max}=10$", "Acyclicity only (no resource limit)")):
        g = [sc[f"{pre}_K{k}"] for k in Ks]
        ax.plot(Ks, [x["exact_ms_median"] for x in g], "o-", color="#c00000", label="exact, median")
        ax.plot(Ks, [x["exact_ms_p95"] for x in g], "o--", color="#c00000", alpha=0.6, label="exact, 95th percentile")
        ax.plot(Ks, [x["exact_ms_max"] for x in g], "o:", color="#c00000", alpha=0.6, label="exact, maximum")
        ax.plot(Ks, [x["greedy_ms_median"] for x in g], "s-", color="#1f77b4", label="greedy fallback, median")
        ax.set_yscale("log"); ax.set_xlabel("Node slots $K$"); ax.set_title(title); ax.grid(alpha=0.3, which="both"); ax.set_xticks(Ks)
    axs[0].set_ylabel("Projection time (ms)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); save(fig, "fig_scaling")
    lines = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule", " & \\multicolumn{3}{c}{Exact projection (ms)} & Greedy & \\multicolumn{2}{c}{Greedy distortion} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){6-7}", "Setting, $K$ & median & p95 & max & median (ms) & / exact & optimal \\\\", "\\midrule"]
    for pre, lab in (("budget", "$\\kappa_{\\max}=10$"), ("acyclic_only", "acyclic only")):
        for k in Ks:
            x = sc[f"{pre}_K{k}"]
            lines.append(f"{lab}, {k} & {x['exact_ms_median']:.2f} & {x['exact_ms_p95']:.1f} & {x['exact_ms_max']:.1f} & {x['greedy_ms_median']:.3f} & "
                         f"{x['greedy_over_exact_median']:.2f} & {100*x['greedy_optimal_share']:.0f}\\% \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"; lines.append("\\end{tabular}"); tex("table_scaling.tex", "\n".join(lines))

# ================================================================== exploratory study, re-analysed with datasets as blocks
expl = [json.loads(l) for l in open(os.path.join(HERE, "results.jsonl"))]
for r in expl: r["vloss"] = 1 - val_auc(r)
EDS = ["blood_transfusion", "credit_g", "vehicle", "diabetes", "qsar_biodeg"]; EM = ["RS", "TPE", "GA", "SMAC", "TPOT", "RPSO", "NOSH", "NOPROJ", "DP", "SP"]
EL = table_means(expl, EM, EDS, "vloss"); EA = table_means(expl, EM, EDS, "test_auc")
efl = friedman(EL[:, :6], EM[:6], True); efa = friedman(EA[:, :6], EM[:6], False)
stats["exploratory"] = dict(friedman_loss=efl, friedman_auc=efa, mean_loss={m: float(np.mean(EL[:, i])) for i, m in enumerate(EM)},
                            mean_auc={m: float(np.mean(EA[:, i])) for i, m in enumerate(EM)})
say("exploratory (5 datasets as blocks) loss:", {m: round(v, 2) for m, v in efl["avg_rank"].items()}, f"p={efl['p']:.3g} CD={efl['cd']:.2f}")
say("exploratory test AUC:", {m: round(v, 2) for m, v in efa["avg_rank"].items()}, f"p={efa['p']:.3g} CD={efa['cd']:.2f}")
ENAME = dict(NAME, SMAC="SMAC3", NOSH="Repair-PSO, no rungs", NOPROJ="Heuristic-repair PSO", RPSO="Repair-PSO (with rungs)")
lines = ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule", "Method & Mean loss & Loss rank & Mean test AUC & AUC rank \\\\", "\\midrule"]
for i, m in enumerate(EM):
    lr = f"{efl['avg_rank'][m]:.1f}" if m in efl["avg_rank"] else "--"; ar = f"{efa['avg_rank'][m]:.1f}" if m in efa["avg_rank"] else "--"
    lines.append(f"{ENAME[m]} & {np.mean(EL[:, i]):.4f} & {lr} & {np.mean(EA[:, i]):.4f} & {ar} \\\\")
    if i == 5: lines.append("\\midrule")
lines += ["\\bottomrule", "\\end{tabular}"]; tex("table_exploratory.tex", "\n".join(lines))

json.dump(stats, open(os.path.join(R, "stats_journal.json"), "w"), indent=1, default=float)
say("done")
