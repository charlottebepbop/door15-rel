#!/usr/bin/env bash
# Run a fresh end-to-end training and evaluation pass using hosted TabPFN API quota.
# For zero-credit offline rescoring of saved predictions, run:
#   python src/evaluate.py && python src/build_readme.py
# This script requires Python 3.12, uv, the Kaggle Olist CSVs, and TABPFN_TOKEN.
# It does not recreate the archived results/leaky_first_attempt/ run.
set -euo pipefail
RAW=${1:-data/olist}            # folder with the Kaggle Olist CSVs
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
python src/prepare_data.py "$RAW" data/prepared
python src/check_task.py                       # prints cohort sizes, no API calls
python src/run_rel.py                          # TabPFN-Rel, hosted (uses API quota)
python src/flat_baselines.py --tabpfn          # LightGBM + hosted TabPFN on the flat tables (uses API quota)
python src/evaluate.py                         # writes results/results.json and results/results.md
python src/build_readme.py                     # refreshes README.md from results/results.md
