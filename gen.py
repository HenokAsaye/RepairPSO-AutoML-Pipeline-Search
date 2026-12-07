"""Builds Tables 2-3 (out/table2.tex, out/table3.tex), the figures (out/*.pdf and out/*.svg) and
out/stats.json from results.jsonl. Usage: python gen.py"""
import json, os, numpy as np, platform
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, mannwhitneyu, t as tdist
os.makedirs("out", exist_ok=True)
R = [json.loads(l) for l in open("results.jsonl")]
DS = ["blood_transfusion","credit_g","vehicle"]
DSN = {"blood_transfusion":"blood-transfusion (OpenML 1464)","credit_g":"credit-g (OpenML 31)","vehicle":"vehicle (OpenML 54)"}
NRUNS = 30; ALPHA = 0.05
def get(ds, m, key="best"):
    rs = sorted([r for r in R if r["ds"]==ds and r["m"]==m], key=lambda r: r["seed"])
    assert len(rs) == NRUNS, f"{ds}/{m}: {len(rs)} runs in results.jsonl, expected {NRUNS} - run run.py first"
    return np.array([r[key] for r in rs]) if key!="hist" else np.array([r["hist"] for r in rs])
def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); adj = np.empty(len(ps)); run = 0; n = len(ps)
    for rank, i in enumerate(o): run = max(run, (n-rank)*ps[i]); adj[i] = min(1, run)
    return adj
def p_wilcoxon(a, b):
    """Two-sided Wilcoxon signed-rank test, runs paired by seed index; p = 1 if all paired differences are 0."""
    return 1.0 if np.all(a == b) else float(wilcoxon(a, b).pvalue)
def p_mwu(a, b): return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
def fp(p): return "$<0.001$" if p < 0.001 else f"${p:.3f}$"
MAIN = [("RS","Random Search"),("TPE","TPE (from scratch)"),("GA","GA (from scratch)"),("TPOT","TPOT (graph)$^\\dagger$"),("PSO","Repair-PSO (ours)")]
ABL = [("PSO","Full Repair-PSO","Complete method (all components)"),("V1","V1","without dynamic inertia decay ($w_t=0.65$ constant)"),
       ("V2","V2","without boundary repair (step 1 of $R$)"),("V3","V3","without acyclicity and budget repair (infeasible $\\Rightarrow L=1$)"),
       ("V4","V4","without the mutation step ($p_m=0$)")]
ALL = [m for m,_ in MAIN] + ["V1","V2","V3","V4"]
stats = {}

def compare(ds, comps):
    """Wilcoxon (paired by seed, Holm) and Mann-Whitney U (unpaired, Holm) of Repair-PSO against each method."""
    ref = get(ds, "PSO")
    pw = np.array([p_wilcoxon(ref, get(ds, m)) for m in comps]); pwh = holm(pw)
    pm = np.array([p_mwu(ref, get(ds, m)) for m in comps]); pmh = holm(pm)
    out = {}
    for i, m in enumerate(comps):
        b = get(ds, m)
        out[m] = dict(p=pw[i], ph=pwh[i], pmw=pm[i], pmwh=pmh[i],
                      sig_w=bool(pwh[i] < ALPHA), sig_mw=bool(pmh[i] < ALPHA),
                      wins=int((ref < b).sum()), losses=int((ref > b).sum()), ties=int((ref == b).sum()))
        out[m]["tests_agree"] = out[m]["sig_w"] == out[m]["sig_mw"]
    return out

# ---- Table 2
lines = []
for ds in DS:
    fbest = min(get(ds, m).min() for m in ALL)
    stats[ds] = {"fbest": float(fbest)}
    comps = [m for m,_ in MAIN if m != "PSO"]
    stats[ds]["main"] = cmp = compare(ds, comps)
    stats[ds]["summary"] = {}
    lines.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\textit{{{DSN[ds]}}} --- best-known fitness $f^\\ast={fbest:.4f}$}} \\\\\n\\midrule")
    for m, nm in MAIN:
        b = get(ds, m); gap = 100*(b.mean()-fbest)
        ba = get(ds, m, "test_bacc"); au = get(ds, m, "test_auc")
        stats[ds]["summary"][m] = dict(mean=b.mean(), sd=b.std(ddof=1), best=b.min(), gap_pp=gap, test_bacc=np.nanmean(ba),
                                       test_auc=np.nanmean(au), eval_time=get(ds, m, "acct_eval_time").mean(),
                                       repairs=get(ds, m, "repairs").mean())
        if m == "PSO": pcol, hcol = "Reference", "Reference"
        else: pcol, hcol = fp(cmp[m]["p"]), fp(cmp[m]["ph"])
        nm2 = f"\\textbf{{{nm}}}" if m == "PSO" else nm
        lines.append(f"{nm2} & {b.mean():.4f} & $\\pm${b.std(ddof=1):.4f} & {b.min():.4f} & {gap:.2f} & {np.nanmean(ba):.3f} & {np.nanmean(au):.4f} & {pcol} & {hcol} \\\\")
    lines.append("\\midrule")
T2_HEAD = ["\\begin{tabular}{lcccccccc}", "\\toprule",
           "Method & Mean $f$ & Std & Best $f$ & Gap (pp) & Test BA & Test AUC & $p$ & $p_{\\text{Holm}}$ \\\\", "\\midrule"]
T_FOOT = ["\\bottomrule", "\\end{tabular}"]
# the whole tabular is written here: \input inside a tabular before \multicolumn fails in current LaTeX
open("out/table2.tex","w").write("\n".join(T2_HEAD + lines[:-1] + T_FOOT) + "\n")

# ---- Table 3
lines = []
for ds in DS:
    ref = get(ds, "PSO"); comps = ["V1","V2","V3","V4"]
    stats[ds]["abl"] = cmp = compare(ds, comps)
    for m in comps:
        b = get(ds, m); cmp[m].update(mean=b.mean(), loss_pct=100*(b.mean()-ref.mean())/ref.mean(),
                                      eval_time=get(ds, m, "acct_eval_time").mean(), repairs=get(ds, m, "repairs").mean())
    lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{DSN[ds]}}}}} \\\\\n\\midrule")
    for m, vid, desc in ABL:
        b = get(ds, m); d = 100*(b.mean()-ref.mean())/ref.mean()
        if m == "PSO": dcol, pcol, hcol = "Reference", "--", "--"
        else:
            dcol = f"{d:+.2f}\\% ({'degraded' if d>0 else 'improved'})"; pcol = fp(cmp[m]["p"]); hcol = fp(cmp[m]["ph"])
        lines.append(f"{vid} & {desc} & {b.mean():.4f} & {dcol} & {pcol} & {hcol} \\\\")
    lines.append("\\midrule")
T3_HEAD = ["\\begin{tabular}{lp{5.6cm}cccc}", "\\toprule",
           "ID & Configuration & Mean $f$ & Performance loss & $p$ & $p_{\\text{Holm}}$ \\\\", "\\midrule"]
open("out/table3.tex","w").write("\n".join(T3_HEAD + lines[:-1] + T_FOOT) + "\n")

# ---- figures (PDF for LaTeX, SVG as the vector source required by the assignment)
cols = {"RS":"#888888","TPE":"#1f77b4","GA":"#2ca02c","TPOT":"#e377c2","PSO":"#d62728","V1":"#ff7f0e","V2":"#9467bd","V3":"#8c564b","V4":"#17becf"}
mk = {"RS":"-","TPE":"-","GA":"-","TPOT":"-","PSO":"-","V1":"--","V2":"--","V3":"--","V4":"--"}
lab = dict(MAIN); lab["TPOT"] = "TPOT (graph)"; lab.update({"V1":"V1 no inertia decay","V2":"V2 no boundary repair","V3":"V3 no struct. repair","V4":"V4 no mutation"})
def conv(methods, fn, ylim_from=10):
    """ylim_from: the y-axis range covers the curves from this evaluation on (earlier values may be clipped)."""
    fig, axs = plt.subplots(1, len(DS), figsize=(13.5, 4.0))
    for ax, ds in zip(axs, DS):
        lo, hi = np.inf, -np.inf
        for m in methods:
            H = get(ds, m, "hist"); mu = H.mean(0); se = H.std(0, ddof=1)/np.sqrt(NRUNS)*tdist.ppf(.975, NRUNS-1); x = np.arange(1, H.shape[1]+1)
            ax.plot(x, mu, mk[m], color=cols[m], lw=1.8 if m=="PSO" else 1.3, label=lab[m]); ax.fill_between(x, mu-se, mu+se, color=cols[m], alpha=.12)
            lo = min(lo, (mu-se)[ylim_from-1:].min()); hi = max(hi, (mu+se)[ylim_from-1:].max())
        pad = 0.05*(hi-lo) if hi > lo else 1e-3
        ax.set_xlim(10, H.shape[1]); ax.set_ylim(max(0, lo-pad), hi+pad); ax.set_xticks(range(10, H.shape[1]+1, 10)); ax.set_title(DSN[ds], fontsize=10)
        ax.set_xlabel("Fitness evaluations (1 generation = 10 evaluations)"); ax.grid(alpha=.3)
    axs[0].set_ylabel("Best-so-far fitness $f$ (mean, 95% CI)")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=len(methods), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"out/{fn}.pdf"); fig.savefig(f"out/{fn}.svg"); plt.close(fig)
conv(["RS","TPE","GA","TPOT","PSO"], "fig_conv")
conv(["PSO","V1","V2","V3","V4"], "fig_conv_abl", ylim_from=30)
def box(methods, fn):
    fig, axs = plt.subplots(1, len(DS), figsize=(13.5, 3.5))
    for ax, ds in zip(axs, DS):
        bp = ax.boxplot([get(ds, m) for m in methods], patch_artist=True, widths=.55, medianprops=dict(color="k"))
        for p, m in zip(bp["boxes"], methods): p.set_facecolor(cols[m]); p.set_alpha(.55)
        ax.set_xticks(range(1, len(methods)+1)); ax.set_xticklabels([{"PSO":"Repair-PSO"}.get(m, m) for m in methods], fontsize=9); ax.set_title(DSN[ds], fontsize=10); ax.grid(alpha=.3, axis="y")
    axs[0].set_ylabel(f"Final best fitness $f$ ({NRUNS} runs)"); fig.tight_layout(); fig.savefig(f"out/{fn}.pdf"); fig.savefig(f"out/{fn}.svg"); plt.close(fig)
box(["RS","TPE","GA","TPOT","PSO"], "fig_box"); box(["PSO","V1","V2","V3","V4"], "fig_box_abl")

# ---- environment and report
import sklearn, scipy
stats["environment"] = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                            sklearn=sklearn.__version__, matplotlib=matplotlib.__version__)
json.dump(stats, open("out/stats.json","w"), default=float, indent=1)
print("environment:", stats["environment"])
for ds in DS:
    print(f"\n== {ds}: best-known f* = {stats[ds]['fbest']:.4f}")
    for m, v in stats[ds]["summary"].items():
        print(f"  {m:4s} mean {v['mean']:.4f} sd {v['sd']:.4f} best {v['best']:.4f} gap {v['gap_pp']:.2f}pp "
              f"testBA {v['test_bacc']:.3f} testAUC {v['test_auc']:.4f} time {v['eval_time']:.1f}s repairs {v['repairs']:.1f}")
    for fam in ("main", "abl"):
        for m, v in stats[ds][fam].items():
            extra = f" mean {v['mean']:.4f} loss {v['loss_pct']:+.2f}% time {v['eval_time']:.1f}s" if fam == "abl" else ""
            print(f"  PSO vs {m:3s} Wilcoxon p {v['p']:.4f} Holm {v['ph']:.4f} | MWU p {v['pmw']:.4f} Holm {v['pmwh']:.4f} | "
                  f"PSO better {v['wins']}/{NRUNS} worse {v['losses']} ties {v['ties']}{extra}")
disagree = [(ds, m) for ds in DS for fam in ("main","abl") for m, v in stats[ds][fam].items() if not v["tests_agree"]]
for ds in DS:
    if all(r.get("n_invalid") is not None for r in R if r["ds"]==ds and r["m"]=="TPOT"):
        print(ds, "TPOT invalid/timed-out evaluations per run (mean):", np.mean(get(ds, "TPOT", "n_invalid")))
print("\nWilcoxon and Mann-Whitney (both Holm-corrected) reach different conclusions for:", disagree or "none")
print("Wrote out/table2.tex, out/table3.tex, out/fig_*.pdf, out/fig_*.svg, out/stats.json")
