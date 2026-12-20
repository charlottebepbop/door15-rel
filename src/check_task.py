import warnings; warnings.filterwarnings("ignore")
from tabpfn_rel import PredictiveContext, PredictiveQuerySpec
spec = PredictiveQuerySpec.from_yaml("config/late_delivery.yaml", data_dir="data/prepared")
pq = PredictiveContext(spec)
print("built")
src = pq._source
sp = src.inner_split() if hasattr(src,"inner_split") else None
print(type(sp))
t = pq.task
for name in ["train","val","test"]:
    try:
        tab = t.get_table(name, mask_input_cols=False)
        print(name, len(tab.df), tab.df.late.mean() if "late" in tab.df else None, tab.df.timestamp.min(), tab.df.timestamp.max())
    except Exception as e: print(name, "ERR", repr(e)[:300])
lab = pq.compute_test_labels()
print("test labels", len(lab), lab.late.sum(), lab.late.mean())
