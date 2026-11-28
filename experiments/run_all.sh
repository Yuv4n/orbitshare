#!/usr/bin/env bash
# Reproduce every result and figure, in dependency order.
# Needs the conda environment (environment.yml) for the cascade experiments; about 90 minutes on an M1 Pro.
set -euo pipefail
run() { local t=$SECONDS; echo ">> $*"; "$@"; echo "<< $((SECONDS - t)) s: $*"; }
cd "$(dirname "$0")"

run python walker_search.py        # results/walker_search.csv, walker_background.csv, walker_best.json
run python ablate_greedy.py        # results/ablate_greedy.csv
run python numerics.py             # results/numerics.csv
run python exp_a_growth.py         # results/exp_a.csv, config_<rule>.npz
run python bench.py                # results/bench.csv
run python bench_cascade.py        # results/bench_cascade.csv (needs config_greedy_maximin.npz)

run python exp_b_drift.py --rule all --days 2 --bin-hours 1                   # first 48 h, hourly
run python exp_b_drift.py --rule all --days 30                                # 30 days, daily
run python exp_b_drift.py --rule greedy_maximin --days 30 --model full        # J3, J4, C22/S22 robustness
run python exp_b_drift.py --rule walker --days 30 --model full
run python exp_b_drift.py --rule kronecker --days 30 --model full
run python exp_b_drift.py --rule greedy_maximin --days 7 --init osculating    # naive initialisation
run python exp_b_drift.py --rule greedy_maximin --days 2 --bin-hours 1 --init osculating

run python first_conjunction.py     # results/first_conjunction.csv: time to first conjunction

run python exp_d_time_aware.py     # results/exp_d_time_aware.csv, config_time_aware_<c>km.npz
run python calibrate_margin.py     # results/calibrate_margin.csv: screening margin against cascade
run python first_conjunction.py --rules greedy_maximin time_aware_30km time_aware_50km time_aware_69km \
    --hours 14 --step-minutes 10 --out first_conjunction_time_aware.csv
run python exp_b_drift.py --rule time_aware_50km --days 2 --bin-hours 1       # first 48 h of the time-aware placement
run python exp_b_drift.py --rule time_aware_50km --days 30                    # its own constellation over 30 days

run python exp_d_holdout.py    # results/exp_d_holdout.csv: the screening margin on held-out scenarios
run python exp_c_shells.py         # results/exp_c_shells*.csv: operators in separated shells
run python exp_e_collision.py --rules random walker kronecker halton greedy_maximin time_aware_50km
                               # results/exp_e_collision.csv, exp_e_sigma.csv: collision-probability indicators
run python exp_e_collision.py --rules random greedy_maximin --days 60 --out exp_e_collision_60d
                               # 60-day extension, for the small-sigma comparison

run python validate_shortperiod.py   # results/shortperiod_validation.csv: the correction against cascade
run python exp_e_corrected.py          # results/exp_e_collision_v2.csv, exp_e_sigma_v2.csv, shortperiod_pairs.csv, shortperiod_shared.csv
run python derive_margin.py            # results/margin_derived.csv: the screening margin from the displacement

run python plotting.py             # figures/*.png
