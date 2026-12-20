"""Hand-flattened baselines on the same anchors, cohorts and split as TabPFN-Rel.

Cohort: for each anchor t, orders placed in (t - 14 days, t] that were delivered.
Train anchors: 14-day steps back from val_timestamp, excluding val and test anchors,
matching the RelBench convention used by TabPFN-Rel.
Two feature sets:
  basic    : everything known about the order itself at purchase (items, payments,
             customer and seller state, promised days)
  history  : basic + seller and region delivery history as of the anchor time t
             (only deliveries finished at or before t). This is the part that is
             hard to flatten by hand without leaking the future.
Models: LightGBM always. TabPFN (hosted) with --tabpfn on the flat table.
"""
import argparse, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score

P = "data/prepared/"
TD = pd.Timedelta("14 days")
VAL = pd.Timestamp("2018-06-15"); TEST = pd.Timestamp("2018-08-15")

orders = pd.read_csv(P + "orders.csv", parse_dates=["order_purchase_timestamp"])
items = pd.read_csv(P + "order_items.csv")
pay = pd.read_csv(P + "order_payments.csv")
cust = pd.read_csv(P + "customers.csv")
sel = pd.read_csv(P + "sellers.csv")
prod = pd.read_csv(P + "products.csv")
dlv = pd.read_csv(P + "deliveries.csv", parse_dates=["delivered_ts"])

# ---- static per-order features (no time dependence) ----
it = items.merge(prod, on="product_id", how="left").merge(sel, on="seller_id", how="left")
it["vol"] = it.product_length_cm * it.product_height_cm * it.product_width_cm
g = it.groupby("order_id")
st = pd.DataFrame({
    "n_items": g.size(), "n_products": g.product_id.nunique(), "n_sellers": g.seller_id.nunique(),
    "price_sum": g.price.sum(), "freight_sum": g.freight_value.sum(),
    "weight_sum": g.product_weight_g.sum(), "weight_max": g.product_weight_g.max(),
    "vol_sum": g.vol.sum(), "photos_mean": g.product_photos_qty.mean(),
    "ship_limit_days_min": g.shipping_limit_days.min(),
    "seller_state": g.seller_state.agg(lambda s: s.mode().iat[0] if len(s.mode()) else None),
    "category": g.product_category_name.agg(lambda s: s.mode().iat[0] if len(s.mode()) else None),
    "first_seller": g.seller_id.first(),
})
pg = pay.groupby("order_id")
pf = pd.DataFrame({"n_pay": pg.size(), "pay_value": pg.payment_value.sum(),
                   "pay_installments_max": pg.payment_installments.max(),
                   "pay_type": pg.payment_type.agg(lambda s: s.mode().iat[0])})
base = orders.merge(cust[["customer_id", "customer_state"]], on="customer_id", how="left") \
    .merge(st, left_on="order_id", right_index=True, how="left") \
    .merge(pf, left_on="order_id", right_index=True, how="left")
base["freight_ratio"] = base.freight_sum / base.price_sum.replace(0, np.nan)
base["same_state"] = (base.customer_state == base.seller_state).astype(float)
for c in ["customer_state", "seller_state", "category", "pay_type"]:
    base[c] = base[c].astype("category")

# ---- delivery outcome per order (the label) ----
lab = dlv.groupby("order_id").agg(late=("late", "max"), delivered_ts=("delivered_ts", "first"))
orders_lab = base.merge(lab, left_on="order_id", right_index=True, how="inner")

def anchors():
    tr = []
    t = VAL - TD
    while t >= orders.order_purchase_timestamp.min():
        tr.append(t); t -= TD
    return sorted(tr)

def cohort(t):
    m = (orders_lab.order_purchase_timestamp > t - TD) & (orders_lab.order_purchase_timestamp <= t) \
        & (orders_lab.delivered_ts > t)          # still in transit at the anchor
    d = orders_lab[m].copy(); d["anchor"] = t
    d["age_days"] = (t - d.order_purchase_timestamp).dt.total_seconds() / 86400
    d["promised_left_days"] = d.promised_days - d.age_days
    return d

# ---- history features as of anchor t ----
dl = dlv.sort_values("delivered_ts")
def history(df, t):
    known = dl[dl.delivered_ts <= t]
    out = df.copy()
    for w, name in [(30, "30d"), (90, "90d"), (10**5, "all")]:
        k = known[known.delivered_ts > t - pd.Timedelta(days=w)] if w < 10**5 else known
        s = k.groupby("seller_id").agg(n=("late", "size"), late=("late", "mean"), delay=("delay_days", "mean"))
        j = out[["first_seller"]].merge(s, left_on="first_seller", right_index=True, how="left")
        out[f"seller_n_{name}"] = j.n.values; out[f"seller_late_{name}"] = j.late.values
        out[f"seller_delay_{name}"] = j.delay.values
    k = known[known.delivered_ts > t - pd.Timedelta(days=30)]
    glob = k.late.mean() if len(k) else np.nan
    out["platform_late_30d"] = glob
    return out

def build(ts, hist):
    parts = [cohort(t) for t in ts]
    parts = [history(p, t) if hist else p for p, t in zip(parts, ts)]
    return pd.concat(parts, ignore_index=True)

DROP = ["delivered_ts", "order_id", "customer_id", "order_purchase_timestamp", "late", "anchor", "first_seller"]
def feats(d): return [c for c in d.columns if c not in DROP]

def metrics(y, p):
    top = max(1, int(round(0.1 * len(y)))); o = np.argsort(-np.asarray(p))[:top]
    return {"roc_auc": float(roc_auc_score(y, p)), "ap": float(average_precision_score(y, p)),
            "recall_top10": float(np.asarray(y)[o].sum() / np.sum(y)),
            "lift_top10": float(np.asarray(y)[o].mean() / np.mean(y))}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tabpfn", action="store_true")
    ap.add_argument("--sets", default="basic,history"); a = ap.parse_args()
    res = {}
    for name in a.sets.split(","):
        hist = name == "history"
        tr = build(anchors(), hist); te = build([TEST], hist)
        f = feats(tr)
        print(name, "train", tr.shape, "test", te.shape, "n_feat", len(f), flush=True)
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
        m.fit(tr[f], tr.late)
        p = m.predict_proba(te[f])[:, 1]
        res[f"lightgbm_{name}"] = {**metrics(te.late, p), "n_test": len(te), "n_pos": int(te.late.sum()), "n_feat": len(f)}
        pd.DataFrame({"order_id": te.order_id, "late": te.late, "pred": p}).to_csv(f"results/lgbm_{name}_preds.csv", index=False)
        print(name, res[f"lightgbm_{name}"], flush=True)
        if a.tabpfn:
            from tabpfn_client import TabPFNClassifier
            X = tr[f].copy(); Xt = te[f].copy()
            for c in X.columns:
                if str(X[c].dtype) == "category":
                    cats = X[c].cat.categories
                    X[c] = pd.Categorical(X[c], categories=cats).codes; Xt[c] = pd.Categorical(Xt[c], categories=cats).codes
            clf = TabPFNClassifier()
            clf.fit(X, tr.late.values)
            p2 = clf.predict_proba(Xt)[:, 1]
            res[f"tabpfn_flat_{name}"] = {**metrics(te.late, p2), "n_test": len(te), "n_pos": int(te.late.sum()), "n_feat": len(f), "n_train": len(tr)}
            pd.DataFrame({"order_id": te.order_id, "late": te.late, "pred": p2}).to_csv(f"results/tabpfn_flat_{name}_preds.csv", index=False)
            print(name, res[f"tabpfn_flat_{name}"], flush=True)
    json.dump(res, open("results/flat_results_" + ("tabpfn" if a.tabpfn else "lgbm") + ".json", "w"), indent=1)
