"""Score every model on the same test cohort. Writes results/results.json and results/results.md."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

R = Path("results")
T = pd.Timestamp("2018-08-15")


def load_promised_timestamps(order_ids: pd.Index) -> pd.Series:
    """Return exact promised delivery timestamps, avoiding floating-point tie artifacts."""
    raw_path = Path("data/olist/olist_orders_dataset.csv")
    if raw_path.exists():
        raw = pd.read_csv(
            raw_path,
            usecols=["order_id", "order_estimated_delivery_date"],
            parse_dates=["order_estimated_delivery_date"],
        ).set_index("order_id")
        return raw.loc[order_ids, "order_estimated_delivery_date"]

    prep_path = Path("data/prepared/orders.csv")
    if prep_path.exists():
        prep = pd.read_csv(
            prep_path,
            usecols=["order_id", "order_purchase_timestamp", "promised_days"],
            parse_dates=["order_purchase_timestamp"],
        ).set_index("order_id")
        sub = prep.loc[order_ids]
        return (sub["order_purchase_timestamp"] + pd.to_timedelta(sub["promised_days"], unit="D")).dt.round("s")

    saved_path = R / "test_cohort_dates.csv"
    if saved_path.exists():
        saved = pd.read_csv(
            saved_path,
            usecols=["order_id", "order_estimated_delivery_date"],
            parse_dates=["order_estimated_delivery_date"],
        ).set_index("order_id")
        return saved.loc[order_ids, "order_estimated_delivery_date"]

    raise FileNotFoundError(
        "No order date source found. Provide data/olist/olist_orders_dataset.csv, "
        "data/prepared/orders.csv, or results/test_cohort_dates.csv."
    )


rel = pd.read_csv(R / "rel_preds.csv").rename(columns={"late_pred": "pred"})
assert not rel["order_id"].duplicated().any(), "Duplicate order_id in rel_preds.csv"
assert not rel[["order_id", "late", "pred"]].isna().any().any(), "NaN values in rel_preds.csv"

base = rel[["order_id", "late"]].copy()
idx = pd.Index(base["order_id"])
yv = base["late"].astype(int).values
n_cohort = len(idx)

promised_ts = load_promised_timestamps(idx)
assert len(promised_ts) == n_cohort and not promised_ts.isna().any(), "Missing promised timestamps"

# Exact timestamp comparison avoids floating-point tie artifacts in promised_days - age
overdue = (promised_ts < T).astype(int).values
earliest_deadline_score = -promised_ts.astype("int64").values.astype(float)

models = {
    "Rule: earliest promised delivery date": pd.Series(earliest_deadline_score, index=idx),
    "TabPFN-Rel (linked tables, hosted)": rel.set_index("order_id")["pred"],
}

for key, name in [
    ("tabpfn_flat_history", "TabPFN on hand-flattened table + seller history"),
    ("tabpfn_flat_basic", "TabPFN on hand-flattened table, without delivery history"),
    ("lgbm_history", "LightGBM on hand-flattened table + seller history"),
    ("lgbm_basic", "LightGBM on hand-flattened table, without delivery history"),
]:
    d = pd.read_csv(R / f"{key}_preds.csv")
    assert not d["order_id"].duplicated().any(), f"Duplicate order_id in {key}_preds.csv"
    assert len(d) == n_cohort, f"Cohort size mismatch in {key}_preds.csv: {len(d)} != {n_cohort}"
    assert set(d["order_id"]) == set(idx), f"Order ID set mismatch in {key}_preds.csv"
    d = d.set_index("order_id").reindex(idx)
    assert not d[["late", "pred"]].isna().any().any(), f"NaN values in {key}_preds.csv"
    assert np.array_equal(d["late"].astype(int).values, yv), f"Label mismatch in {key}_preds.csv"
    models[name] = d["pred"]

models["Rule: already past the promised date"] = pd.Series(overdue.astype(float), index=idx)

P = {k: v.reindex(idx).values for k, v in models.items()}
assert all(len(v) == n_cohort and not np.isnan(v).any() for v in P.values())


def top10(y_true: np.ndarray, y_score: np.ndarray):
    k = int(round(0.1 * len(y_true)))
    order = np.argsort(-y_score, kind="stable")[:k]
    hits = int(y_true[order].sum())
    return hits, float(hits / y_true.sum()), float(y_true[order].mean() / y_true.mean())


rng = np.random.default_rng(0)
B = 1000
boots = [rng.integers(0, n_cohort, n_cohort) for _ in range(B)]
nov = overdue == 0

out = {
    "n_test": int(n_cohort),
    "n_pos": int(yv.sum()),
    "base_rate": float(yv.mean()),
    "overdue_share": float(overdue.mean()),
    "overdue_pos_rate": float(yv[overdue == 1].mean()),
    "not_overdue_pos_rate": float(yv[nov].mean()),
    "top10_k": int(round(0.1 * n_cohort)),
    "models": {},
}

for k, p in P.items():
    auc = float(roc_auc_score(yv, p))
    ap = float(average_precision_score(yv, p))
    hits, rc, lf = top10(yv, p)
    a_b, p_b = [], []
    for b in boots:
        if yv[b].sum() in (0, len(b)):
            continue
        a_b.append(roc_auc_score(yv[b], p[b]))
        p_b.append(average_precision_score(yv[b], p[b]))
    auc_no = float(roc_auc_score(yv[nov], p[nov])) if len(set(p[nov])) > 1 else None
    out["models"][k] = {
        "roc_auc": auc,
        "roc_auc_ci": [float(np.percentile(a_b, 2.5)), float(np.percentile(a_b, 97.5))],
        "ap": ap,
        "ap_ci": [float(np.percentile(p_b, 2.5)), float(np.percentile(p_b, 97.5))],
        "top10_hits": hits,
        "recall_top10": rc,
        "lift_top10": lf,
        "roc_auc_not_yet_overdue": auc_no,
    }

# Paired bootstrap differences: TabPFN-Rel minus each other model
relk = "TabPFN-Rel (linked tables, hosted)"
out["paired_vs_rel"] = {}
nov_idx = np.where(nov)[0]
boots_nov = [rng.integers(0, len(nov_idx), len(nov_idx)) for _ in range(B)]

for k, p in P.items():
    if k == relk:
        continue
    da, dp = [], []
    for b in boots:
        if yv[b].sum() in (0, len(b)):
            continue
        da.append(roc_auc_score(yv[b], P[relk][b]) - roc_auc_score(yv[b], p[b]))
        dp.append(average_precision_score(yv[b], P[relk][b]) - average_precision_score(yv[b], p[b]))

    if len(set(p[nov])) > 1:
        y_nov = yv[nov]
        rel_nov = P[relk][nov]
        p_nov = p[nov]
        d_nov = []
        for b in boots_nov:
            if y_nov[b].sum() in (0, len(b)):
                continue
            d_nov.append(roc_auc_score(y_nov[b], rel_nov[b]) - roc_auc_score(y_nov[b], p_nov[b]))
        nov_mean = float(np.mean(d_nov))
        nov_ci = [float(np.percentile(d_nov, 2.5)), float(np.percentile(d_nov, 97.5))]
    else:
        nov_mean = None
        nov_ci = None

    out["paired_vs_rel"][k] = {
        "auc_diff_mean": float(np.mean(da)),
        "auc_diff_ci": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
        "ap_diff_mean": float(np.mean(dp)),
        "ap_diff_ci": [float(np.percentile(dp, 2.5)), float(np.percentile(dp, 97.5))],
        "auc_not_yet_overdue_diff_mean": nov_mean,
        "auc_not_yet_overdue_diff_ci": nov_ci,
    }

with open(R / "results.json", "w") as f:
    json.dump(out, f, indent=1, allow_nan=False)

L = [
    f"Test cohort: {out['n_test']} orders outstanding at {T.date()}, {out['n_pos']} late ({out['base_rate']:.3f}).",
    f"Already past the promised date at the anchor: share {out['overdue_share']:.3f}, late rate {out['overdue_pos_rate']:.3f}; not yet overdue late rate {out['not_overdue_pos_rate']:.3f}.",
    "",
    "| Model | ROC-AUC (95% CI) | AP (95% CI) | Top 10% late hits (recall) | Lift top 10% | AUC, not yet overdue |",
    "|---|---|---|---|---|---|",
]
for k, m in out["models"].items():
    nov_str = f"{m['roc_auc_not_yet_overdue']:.3f}" if m["roc_auc_not_yet_overdue"] is not None else "n/a"
    L.append(
        f"| {k} | {m['roc_auc']:.3f} ({m['roc_auc_ci'][0]:.3f} to {m['roc_auc_ci'][1]:.3f}) "
        f"| {m['ap']:.3f} ({m['ap_ci'][0]:.3f} to {m['ap_ci'][1]:.3f}) "
        f"| {m['top10_hits']}/{out['n_pos']} ({m['recall_top10']:.3f}) "
        f"| {m['lift_top10']:.2f} | {nov_str} |"
    )

L += [
    "",
    "Paired bootstrap, TabPFN-Rel minus the other model (mean and 95% CI):",
    "",
    "| Other model | ROC-AUC diff | AP diff | Not-yet-overdue AUC diff |",
    "|---|---|---|---|",
]
for k, d in out["paired_vs_rel"].items():
    if d["auc_not_yet_overdue_diff_mean"] is not None:
        nov_diff = (
            f"{d['auc_not_yet_overdue_diff_mean']:+.3f} "
            f"({d['auc_not_yet_overdue_diff_ci'][0]:+.3f} to {d['auc_not_yet_overdue_diff_ci'][1]:+.3f})"
        )
    else:
        nov_diff = "n/a"
    L.append(
        f"| {k} | {d['auc_diff_mean']:+.3f} ({d['auc_diff_ci'][0]:+.3f} to {d['auc_diff_ci'][1]:+.3f}) "
        f"| {d['ap_diff_mean']:+.3f} ({d['ap_diff_ci'][0]:+.3f} to {d['ap_diff_ci'][1]:+.3f}) "
        f"| {nov_diff} |"
    )

(R / "results.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
