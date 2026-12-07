import json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
R = [json.loads(l) for l in open("results.jsonl")]
df = pd.DataFrame([{k: v for k, v in r.items() if k != "hist"} for r in R])
names = {"RS":"Random Search","TPE":"TPE (from scratch)","GA":"GA (from scratch)","PSO":"Repair-PSO (ours)","TPOT":"TPOT"}
for ds in ["blood_transfusion","credit_g","vehicle"]:
    d = df[df.ds==ds]; fbest = d.best.min()
    print("\n==", ds, "best-known", round(fbest,4))
    ref = d[d.m=="PSO"].sort_values("seed").best.values
    for m in ["RS","TPE","GA","TPOT","PSO","V1","V2","V3","V4"]:
        x = d[d.m==m].sort_values("seed"); b = x.best.values
        p = wilcoxon(ref, b).pvalue if m!="PSO" else float("nan")
        print(f"{m:4s} mean {b.mean():.4f} sd {b.std(ddof=1):.4f} min {b.min():.4f} gap {100*(b.mean()-fbest):.2f}pp p={p:.4g} bacc {x.test_bacc.mean():.3f} auc {x.test_auc.mean():.4f} rep {x.repairs.mean():.1f} t {x.acct_eval_time.mean():.1f}s")
