#!/usr/bin/env bash
# Reproduce every result and figure, in dependency order.
# Needs the conda environment (environment.yml) for Experiment B; about 30 minutes on 2 CPU cores.
set -euo pipefail
cd "$(dirname "$0")"

python walker_search.py        # results/walker_search.csv, walker_background.csv, walker_best.json
python ablate_greedy.py        # results/ablate_greedy.csv
python numerics.py             # results/numerics.csv
python exp_a_growth.py         # results/exp_a.csv, config_<rule>.npz
python bench.py                # results/bench.csv
python bench_cascade.py        # results/bench_cascade.csv (needs config_greedy_maximin.npz)

python exp_b_drift.py --rule all --days 2 --bin-hours 1                   # first 48 h, hourly
python exp_b_drift.py --rule all --days 30                                # 30 days, daily
python exp_b_drift.py --rule greedy_maximin --days 30 --model full        # J3, J4, C22/S22 robustness
python exp_b_drift.py --rule walker --days 30 --model full
python exp_b_drift.py --rule kronecker --days 30 --model full
python exp_b_drift.py --rule greedy_maximin --days 7 --init osculating    # naive initialisation
python exp_b_drift.py --rule greedy_maximin --days 2 --bin-hours 1 --init osculating

python first_conjunction.py     # results/first_conjunction.csv: time to first conjunction

python plotting.py             # figures/*.png
