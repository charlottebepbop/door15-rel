"""Run TabPFN-Rel on the linked Olist tables and save test predictions."""
import argparse, time, warnings, json
warnings.filterwarnings("ignore")
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from tabpfn_rel import PredictiveContext, PredictiveQuery, PredictiveQuerySpec, TabPFNRel

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config/late_delivery.yaml")
ap.add_argument("--data-dir", default="data/prepared")
ap.add_argument("--model", default="client")
ap.add_argument("--out", default="results/rel_preds.csv")
a = ap.parse_args()

spec = PredictiveQuerySpec.from_yaml(a.config, data_dir=a.data_dir)
pq = PredictiveContext(spec)
model = TabPFNRel(model=a.model)
t0 = time.time()
model.fit(pq, n_trials=0, seed=0, cache_dir="cache")
t_fit = time.time() - t0
labels = pq.compute_test_labels()
t0 = time.time()
preds = model.predict(PredictiveQuery(entities=labels[pq.task.entity_col].tolist(), at_timestamp="test_timestamp"))
t_pred = time.time() - t0
scored = labels.merge(preds, on=[pq.task.time_col, pq.task.entity_col], how="outer", validate="one_to_one", indicator=True)
assert scored["_merge"].eq("both").all()
scored = scored.drop(columns="_merge")
y, p = scored["late"], scored["late_pred"]
scored.to_csv(a.out, index=False)
print(json.dumps({"model": a.model, "n_test": len(scored), "n_pos": int(y.sum()),
  "roc_auc": roc_auc_score(y, p), "ap": average_precision_score(y, p),
  "fit_s": round(t_fit, 1), "predict_s": round(t_pred, 1)}))
