#!/usr/bin/env bash
# Reproduce every number in the README. Needs Python 3.12, uv, the public Olist CSVs and TABPFN_TOKEN.
set -euo pipefail
RAW=${1:-data/olist}            # folder with the Kaggle Olist CSVs
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "tabpfn-rel[api]==0.0.7" lightgbm scikit-learn pandas pyarrow
source .venv/bin/activate
python src/prepare_data.py "$RAW" data/prepared
python src/check_task.py                       # prints cohort sizes, no API calls
python src/run_rel.py                          # TabPFN-Rel, hosted (uses API quota)
python src/flat_baselines.py --tabpfn          # LightGBM + hosted TabPFN on the flat tables (uses API quota)
python src/evaluate.py                         # results/results.md
