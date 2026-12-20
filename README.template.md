# Which in-transit orders will arrive late? TabPFN-Rel on nine linked Olist tables

Entry for Advent of TabPFN-4, Door 15 (TabPFN-Rel Challenge), track "Apply it".

## What it does

The public Olist e-commerce data comes as separate linked tables: orders, order items, payments, customers, sellers, products, product categories, and a log of finished deliveries. This repo gives those nine tables to TabPFN-Rel as they are, with foreign keys and time columns declared in one YAML file. No join into a single table is written by hand for the TabPFN-Rel run.

**Task.** Pick a date (an anchor). Take every order placed in the 14 days before it that has not been delivered yet. Predict whether it will arrive after its promised date. The test anchor is 2018-08-15. Training anchors step back in 14-day blocks from 2018-06-15, so the model never trains on the test period.

**Why it is relational.** The best signal about a late order sits in other tables: how the seller's earlier deliveries went, what else that customer ordered, what the items weigh. The seller history is the hard part to hand-flatten, because every anchor needs its own leak-free cut of the delivery log.

**Comparison on the same orders and the same split:**
- TabPFN-Rel on the linked tables (hosted API, `TabPFNRel(model="client")`).
- TabPFN on a table I flattened by hand, with and without seller delivery history.
- LightGBM on the same two hand-flattened tables.
- A one-line rule: an order already past its promised date is late.

## How TabPFN-Rel is accessed

`pip install "tabpfn-rel[api]==0.0.7"` (Python 3.12), then `TabPFNRel(model="client")` with the hosted TabPFN API. The docs describe it as a harness that builds features by deep feature synthesis over the foreign keys (up to four hops) and sends the flat result to TabPFN for in-context prediction. In this run the cached feature matrix had 485 columns. So "without flattening by hand" means the library does the flattening from the schema.

## How to run

Needs Python 3.12, `uv`, and the public Olist CSVs from Kaggle (`olistbr/brazilian-ecommerce`) in `data/olist/`.

```bash
export TABPFN_TOKEN=...      # your Prior Labs token, never commit it
./run_all.sh data/olist
```

Environment variable names: `TABPFN_TOKEN` (hosted TabPFN and TabPFN-Rel). Nothing else is read.

Files:
- `src/prepare_data.py`: splits the raw CSVs into the nine tables, adds purchase timestamps to items and payments, and builds the `deliveries` log whose time column is the delivery time.
- `config/olist_database.yaml` and `config/late_delivery.yaml`: the schema and the task, including the label query.
- `src/run_rel.py`: fits and predicts with TabPFN-Rel.
- `src/flat_baselines.py`: hand-flattened features, LightGBM and TabPFN.
- `src/evaluate.py`: one scoring script for every model, with bootstrap intervals.

## Results

All numbers below are printed by `src/evaluate.py` (see `results/results.md`).

{{RESULTS}}

## What I found

- TabPFN-Rel matches the best hand-built pipeline. Against TabPFN on my flat table with seller history, the paired difference is within noise on both ROC-AUC and AP (confidence intervals include zero).
- It clearly beats flat tables that only use the order's own fields. That gap is the value of the linked history.
- Against LightGBM with seller history, ROC-AUC is the same. The AP difference is positive but its interval includes zero.
- The rule for orders already past the promised date is a weak baseline, and every model beats it.
- TabPFN-Rel reached the level of my hand-built seller history pipeline from the YAML schema alone.

## A leak I hit and fixed

My first task definition took every order placed in the window, delivered or not. TabPFN-Rel scored a test ROC-AUC of 0.955 and AP of 0.847 on that version (log kept in `results/leaky_first_attempt/`). That was too good. Orders already delivered by the anchor are never late, and the delivery log shows them. The final task keeps only orders still in transit at the anchor. All results above use the fixed version.

## Limitations

- One test anchor (2018-08-15) and one seed. The intervals come from resampling those test orders. They do not cover a different time period.
- The test cohort is small: see the counts in the results section.
- The late rate shifts a lot over time in this data (the training, validation and test anchors had different late rates), so no model here is calibrated for another period.
- Only orders with a recorded delivery are labelled. Cancelled and never-delivered orders are not in the cohort. The "in transit" filter uses the fact that no delivery was recorded by the anchor.
- My flat tables are hand-built and the LightGBM is not tuned. A stronger baseline could narrow the gaps.
- Hand-flattened features use seller history as of the anchor, which mirrors how TabPFN-Rel cuts time. They include order age at the anchor. TabPFN-Rel gets both timestamps and can derive it.
- TabPFN-Rel's training rows and my flat training rows differ by a few orders (see `results/run_rel.log` and `src/flat_baselines.py` output). I did not trace why.
- TabPFN-Rel also builds a history of earlier labels. For training rows, those earlier labels can include outcomes that finish after the row's anchor. The test features cannot, because the test anchor uses only labels up to the validation date. This can hurt the test score. It cannot raise it.
- No graph neural network baseline. Only one dataset.
- The hosted API was used for TabPFN-Rel and for the flat TabPFN runs. Each ran once, apart from the discarded leaky first TabPFN-Rel run. Rate limits did not block anything.
- TabPFN-Rel is an alpha release (v0.0.7).
