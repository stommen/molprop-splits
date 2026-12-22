#!/usr/bin/env bash
# Everything in the README, from a clean checkout, in one command.
# Roughly 30 minutes on 4 CPU cores. No GPU, no network (the raw CSVs are
# committed).
set -euo pipefail
cd "$(dirname "$0")"

python -m pytest -q                       # 35 unit tests, ~1 min
python scripts/run_experiments.py         # the results matrix -> results/*.csv
python scripts/make_figures.py            # figures + results/tables.md
