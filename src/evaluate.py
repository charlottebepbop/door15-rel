"""Score every model on the same test cohort. Writes results/results.json and results.md."""
import json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

R = "results/"
orders = pd.read_csv("data/prepared/orders.csv", parse_dates=["order_purchase_timestamp"]).set_index("order_id")
rel = pd.read_csv(R + "rel_preds.csv").rename(columns={"late_pred": "pred"})
T = pd.Timestamp("2018-08-15")
base = rel[["order_id", "late"]].copy()
age = (T - orders.loc[base.order_id, "order_purchase_timestamp"]).dt.total_seconds().values / 86400
left = orders.loc[base.order_id, "promised_days"].values - age
base["overdue"] = (left < 0).astype(int)
models = {"TabPFN-Rel (linked tables, hosted)": rel.set_index("order_id").pred}
for key, name in [("tabpfn_flat_history", "TabPFN on hand-flattened table + seller history"),
                  ("tabpfn_flat_basic", "TabPFN on hand-flattened table, order-only features"),
                  ("lgbm_history", "LightGBM on hand-flattened table + seller history"),
                  ("lgbm_basic", "LightGBM on hand-flattened table, order-only features")]:
    d = pd.read_csv(f"{R}{key}_preds.csv").set_index("order_id")
    models[name] = d.pred
y = base.set_index("order_id").late
models["Rule: already past the promised date"] = base.set_index("order_id").overdue.astype(float)
idx = y.index
P = {k: v.reindex(idx).values for k, v in models.items()}
assert all(not np.isnan(v).any() for v in P.values())
yv = y.values

def top10(y, p):
    k = int(round(0.1 * len(y))); o = np.argsort(-p, kind="stable")[:k]
    return y[o].sum() / y.sum(), y[o].mean() / y.mean()

rng = np.random.default_rng(0); B = 1000
boots = [rng.integers(0, len(yv), len(yv)) for _ in range(B)]
out = {"n_test": int(len(yv)), "n_pos": int(yv.sum()), "base_rate": float(yv.mean()),
       "overdue_share": float(base.overdue.mean()), "overdue_pos_rate": float(yv[base.overdue.values == 1].mean()),
       "not_overdue_pos_rate": float(yv[base.overdue.values == 0].mean()), "models": {}}
for k, p in P.items():
    auc = roc_auc_score(yv, p); ap = average_precision_score(yv, p); rc, lf = top10(yv, p)
    a_b, p_b = [], []
    for b in boots:
        if yv[b].sum() in (0, len(b)): continue
        a_b.append(roc_auc_score(yv[b], p[b])); p_b.append(average_precision_score(yv[b], p[b]))
    nov = base.overdue.values == 0
    auc_no = roc_auc_score(yv[nov], p[nov]) if len(set(p[nov])) > 1 else float("nan")
    out["models"][k] = {"roc_auc": auc, "roc_auc_ci": [float(np.percentile(a_b, 2.5)), float(np.percentile(a_b, 97.5))],
        "ap": ap, "ap_ci": [float(np.percentile(p_b, 2.5)), float(np.percentile(p_b, 97.5))],
        "recall_top10": rc, "lift_top10": lf, "roc_auc_not_yet_overdue": auc_no}
# paired bootstrap differences vs TabPFN-Rel
relk = "TabPFN-Rel (linked tables, hosted)"
out["paired_vs_rel"] = {}
for k, p in P.items():
    if k == relk: continue
    da, dp = [], []
    for b in boots:
        if yv[b].sum() in (0, len(b)): continue
        da.append(roc_auc_score(yv[b], P[relk][b]) - roc_auc_score(yv[b], p[b]))
        dp.append(average_precision_score(yv[b], P[relk][b]) - average_precision_score(yv[b], p[b]))
    out["paired_vs_rel"][k] = {"auc_diff_mean": float(np.mean(da)), "auc_diff_ci": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
                               "ap_diff_mean": float(np.mean(dp)), "ap_diff_ci": [float(np.percentile(dp, 2.5)), float(np.percentile(dp, 97.5))]}
json.dump(out, open(R + "results.json", "w"), indent=1)
L = [f"Test cohort: {out['n_test']} orders in transit at {T.date()}, {out['n_pos']} late ({out['base_rate']:.3f}).",
     f"Already past the promised date at the anchor: share {out['overdue_share']:.3f}, late rate {out['overdue_pos_rate']:.3f}; not yet overdue late rate {out['not_overdue_pos_rate']:.3f}.", "",
     "| Model | ROC-AUC (95% CI) | AP (95% CI) | Recall in top 10% | Lift top 10% | AUC, not yet overdue |", "|---|---|---|---|---|---|"]
for k, m in out["models"].items():
    L.append(f"| {k} | {m['roc_auc']:.3f} ({m['roc_auc_ci'][0]:.3f} to {m['roc_auc_ci'][1]:.3f}) | {m['ap']:.3f} ({m['ap_ci'][0]:.3f} to {m['ap_ci'][1]:.3f}) | {m['recall_top10']:.3f} | {m['lift_top10']:.2f} | {m['roc_auc_not_yet_overdue']:.3f} |")
L += ["", "Paired bootstrap, TabPFN-Rel minus the other model (mean and 95% CI):", "", "| Other model | AUC diff | AP diff |", "|---|---|---|"]
for k, d in out["paired_vs_rel"].items():
    L.append(f"| {k} | {d['auc_diff_mean']:+.3f} ({d['auc_diff_ci'][0]:+.3f} to {d['auc_diff_ci'][1]:+.3f}) | {d['ap_diff_mean']:+.3f} ({d['ap_diff_ci'][0]:+.3f} to {d['ap_diff_ci'][1]:+.3f}) |")
open(R + "results.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
