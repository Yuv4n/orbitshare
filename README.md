# orbitshare

Closed-form conjunction screening and greedy slot insertion for shared low-Earth-orbit shells, in JAX, validated against ESA's [cascade](https://github.com/esa/cascade).

![CI](https://github.com/Yuv4n/orbitshare/actions/workflows/ci.yml/badge.svg)

> **Headline.** Greedy maximin places 1,000 satellites beside an existing 500-satellite operator with a 69.4 km minimum separation from everything, where random, Halton and Kronecker insertion all leave over 160 pairs under 5 km. Under J2 that clearance holds for 30 days within the new constellation, but against an operator at a different inclination it lasts 2.1 hours in cascade: the two populations drift apart in phase at 7.3° per day, and every cross pair must pass through a collision geometry once per relative cycle. Phasing alone cannot separate operators that share an altitude; altitude can: raising one operator's shell by 20 km removes every cross-operator conjunction for 30 days in cascade, and placing satellites by their predicted time to conjunction delays the first one from 2.1 to 5.4 hours.

## Problem

A new operator deploys satellites one at a time into a circular shell (550 km) that another operator already occupies. Each new satellite needs a right ascension of the ascending node Ω and a phase u. Where should each one go so that close approaches stay rare, within the new constellation and against the existing one, and how long does a good placement stay good once Earth's oblateness (J2) acts?

## Method

- **Closed-form screening.** For two circular orbits of equal radius the minimum separation over all time has a closed form ([Avendaño et al., 2021](https://arxiv.org/abs/2003.11970); Speckman, Lang and Boyce). `orbitshare` implements the arccos form and the half-angle form, vectorised with `jit`, and checks both against brute-force propagation and against an independent dot-product derivation.
- **Insertion rules.** Random; Walker lattice (planes and phasing searched, 1,000/200/54); Kronecker R2 and Halton (2, 3) low-discrepancy sequences; greedy maximin, which places each satellite at the candidate farthest from everything already in orbit.
- **Three follow-ups.** Separated shells (does a radial gap remove cross-operator conjunctions, and how large must it be?); time-aware insertion (place by predicted time to first cross-operator conjunction along the secular J2 drift); collision-probability indicators (a Gaussian encounter-plane Pc in place of a threshold count, with expected collisions integrated along the drift).
- **Validation.** Final configurations are propagated in cascade with J2 (and, as a check, J3, J4 and C22/S22), starting from mean-element-matched states, for 48 hours at hourly resolution and for 30 days.

## Results

Scenario: shell at 550 km; existing operator Walker 53°: 500/20/2; new operator 1,000 satellites at 70°; threshold 5 km. Medians over 10 seeds where the rule is seeded. Pair counts are of pairs closer than the threshold at placement.

| Rule | Own min separation | Min separation to existing | Own pairs < 5 km | Pairs to existing < 5 km | Fill time (M1 Pro) |
|---|---|---|---|---|---|
| Walker 1000/200/54 | 148.1 km | 0.0 km | 0 | 100 | 0.01 s |
| Random | 0.03 km | 0.03 km | 188 | 163 | < 0.01 s |
| Kronecker R2 | 39.4 km | 0.04 km | 0 | 171 | < 0.01 s |
| Halton (2, 3) | 0.02 km | 0.01 km | 236 | 163 | < 0.01 s |
| **Greedy maximin** | **69.4 km** | **69.5 km** | **0** | **0** | 6.8 s |

Under J2 in cascade:

| | Within the new constellation | Against the existing operator |
|---|---|---|
| Greedy, Walker, Kronecker | 0 pairs < 5 km on every day of 30 | ~2,050 pairs per day after day 1 |
| Random, Halton | ~170 pairs per day | ~2,050 pairs per day |
| Greedy, first hours | 0 | first conjunction at 2.15 h; the same rate as every other rule by hour 5 |

![A1](figures/a1_min_separation.png)
![B1](figures/b1_first_48h.png)

### Findings

1. **Greedy maximin is the only rule that avoids both populations at placement.** Walker is best for its own satellites (148 km) but ignores the other operator: none of the 2,340 Walker configurations searched (every divisor of 1,000 as the number of planes, every phasing) leaves fewer than 100 of its satellites within 5 km of the background, and the two within 1% of the best own separation leave 100 and 132.
2. **Against an operator at another inclination, phasing buys hours, not days.** The relative phase between the 53° and 70° populations drifts at 7.32°/day (cascade: 7.317°/day), so greedy's 69 km margin is consumed in about two hours: 1.9 h from the mean drift rate, 2.15 h to the first conjunction in cascade (2.08 h in the analytic re-screen of cascade's states). Because the phase difference sweeps every value, each cross pair must pass through ΔF = 0, where the closed form gives zero separation, once per relative cycle (about 49 days here). Separation between operators therefore has to come from altitude, not phasing.
3. **Within one constellation, good placement lasts.** Satellites sharing an inclination drift together; greedy, Walker and Kronecker keep zero intra-constellation close pairs for 30 days, and so do all three with J3, J4 and C22/S22 switched on.
4. **Initial conditions matter as much as the rule.** Starting every satellite at the same radius gives mean semi-major axes that differ by up to ±8.4 km (first-order theory: −(3/2) J₂ (R⊕²/a) sin²i cos 2u, confirmed numerically), so satellites drift along-track relative to one another at up to ~20°/day and greedy's own constellation develops close pairs within two hours. Matching mean elements (analytic correction, about 40 m residual, then one numerical averaging pass) leaves a residual under 0.3 m, measured with independent multi-orbit averages, and removes the problem entirely.
5. **Numerics.** In float32 the arccos form returns zero for true separations up to 1.6 km (same plane) and 2.9 km (crossing planes), with a worst error of 2.9 km; the half-angle form errs by under 0.24 m in the same tests. Over arbitrary angle differences, where rounding the input angles dominates, the worst float32 errors are 3.1 m and 3.8 km respectively (`results/numerics_random.csv`). `orbitshare` uses the half-angle form throughout, with k evaluated as a hypot so that nearly head-on counter-rotating planes stay accurate in float32.
6. **Walker phasing can be unsafe.** For the background 53°: 500/20/F, every odd F puts 250 pairs on exact collision courses: opposite planes have ΔF = ΔM + π, and ΔM = 2π(F + 2k)/50 equals π only when F is odd. A test checks all twenty phasings.

### Separated shells (Experiment C)

Two circular orbits of radii r₁ and r₂ never come closer than |r₁ − r₂| (the bound is attained; checked numerically over 200 random orbit pairs to 3 nm), so a radial gap above the threshold forbids conjunctions outright. J2 makes the shells wobble radially, which narrows the gap. The operator's 1,000 satellites keep the greedy angular placement and are raised above the 550 km background by each gap; 30 days in cascade under J2 from mean-element states (`results/exp_c_shells*.csv`).

| Gap | Smallest radial clearance | Closest cross-operator approach | Cross pairs < 5 km in 30 days | First conjunction |
|---|---|---|---|---|
| 0 km | −14.5 km | 0.02 km | 61,790 | 2.15 h |
| 5 km | −9.4 km | 0.04 km | 24,930 | 1.34 h |
| 10 km | −4.4 km | 0.18 km | 4,242 | 1.36 h |
| 15 km | +0.6 km | 3.7 km | 52 | 8.8 days |
| **20 km** | +5.6 km | 8.5 km | **0** | none |
| 25 km | +10.6 km | 13.5 km | 0 | none |
| 30 km | +15.7 km | 18.6 km | 0 | none |

The radial clearance is the gap minus 14.5 km: the two shells overlap radially by that much at a gap of zero. A gap must therefore exceed the threshold plus the J2 radial excursion (5 + 14.5 ≈ 19.5 km here); 20 km is the smallest tested gap that works, with 3.5 km to spare. Within the new constellation nothing changes (0 pairs at every gap).

![S1](figures/s1_shells.png)

### Time-aware insertion (Experiment D)

Greedy maximin maximises separation now, and drift consumes it within hours. `orbitshare.timeaware` scores each candidate by its time to first conjunction with the background, evaluating the closed form along the secular relative drift (`drift.relative_drift`) on a grid fine enough not to skip the threshold band, then takes candidates in order of that time, skipping any within a chosen clearance of one already taken. The prediction screens at the threshold plus a margin, because the closed form describes mean elements and J2 short-period terms move satellites by about 10 km. The margin was found against cascade (`results/calibrate_margin.csv`, own clearance 40 km):

| Margin | Predicted first conjunction | Cascade first conjunction |
|---|---|---|
| 0 km | 6.7 h | 0.13 h |
| 10 km | 6.1 h | 0.43 h |
| **20 km** | 5.4 h | 5.3 h |
| 30 km | 4.4 h | 4.4 h |

With the 20 km margin (`results/exp_d_time_aware.csv`, `results/first_conjunction_time_aware.csv`; 1,000 satellites, 2¹⁸-point pool, 22 s on an M1 Pro):

| Rule | Own min separation | Predicted first conjunction | Cascade first conjunction |
|---|---|---|---|
| Greedy maximin | 69.4 km | 1.6 h (2.2 h at 5 km) | 2.15 h |
| Time-aware, 30 km clearance | 30.4 km | 5.4 h | 5.67 h |
| Time-aware, 50 km clearance | 50.9 km | 5.4 h | 5.35 h |
| Time-aware, 69 km clearance | 69.4 km | 3.9 h | 3.79 h |

Time-aware placement delays the first cross-operator conjunction by 2.5× with a 50 km own clearance (smaller than greedy's 69 km, and held for 30 days: zero intra pairs), and by 1.8× at greedy's own 69 km. It buys hours, not days: by hour 12 both placements see the same rate (mean 93 against 92 cross pairs per hour over hours 12–48), because at placement a time-aware satellite sits 25 km from the background rather than 69 km. An own clearance of 20 km or less was not safe in cascade (intra conjunctions within an hour), which is why the clearances start at 30 km.

![T1](figures/t1_time_aware.png)

### Collision-probability indicators (Experiment E)

`orbitshare.collision` gives the probability that a pair with miss vector m and encounter-plane covariance C comes within the hard-body radius (Foster/Chan disc integral; small-disc closed form and quadrature, checked against scipy's non-central χ², adaptive quadrature and Monte Carlo). `orbitshare.exposure` integrates it along a drifting pair's secular trajectory. All values below use an **assumed** isotropic position uncertainty σ = 100 m and hard-body radius 5 m (`configs/scenario.toml`); they rank placements, they do not predict collision rates. Expected collisions in 30 days (`results/exp_e_collision.csv`):

| Rule | Within: closed form | Within: cascade | Against existing: closed form (σ only) | Against existing: with model error | Against existing: cascade |
|---|---|---|---|---|---|
| Random | 11.4 | 1.10 | 4.58 | 0.062 | 0.068 |
| Halton | 6.5 | 0.18 | 4.58 | 0.062 | 0.066 |
| Walker, Kronecker, greedy, time-aware | 0 | 0 | 4.56–4.61 | 0.062 | 0.062–0.080 |

- **Inside a constellation, Pc separates rules that a threshold also separates** (15 random pairs exceed the 10⁻⁴ per-encounter action level, 7 Halton, none for the rest) and weights them by how close they are.
- **Against the other operator every placement is alike**: cross pairs sweep through every phase, so the expectation is placement-independent (the along-drift integral and the phase average, 4.58, agree).
- **The plain closed form overstates by one to two orders of magnitude** when σ is much smaller than the model error. For the 40 intra pairs the closed form puts closest (all under 0.9 km), cascade's smallest distance has a median of 4.9 km (`results/exp_e_short_period.csv`). Widening σ to √(σ² + 7.4 km²) (`collision.effective_sigma`) brings the cross-operator value to cascade's: 0.062 against 0.062–0.080 over six placements at σ = 100 m (the spread is event noise), and 0.061 against 0.069 at σ = 1 km. At σ = 10 m cascade's sum rests on a handful of events (0.04–0.14) and is not informative. The 7.4 km is the one fitted number: calibrated on greedy at σ = 100 m, then tested on the other five rules and the other σ. It does not apply to intra pairs, whose displacement is partly shared, where the closed form still overstates (11.4 against 1.1 for random).
- **Raising the shell removes the risk**: in Experiment C the expected collisions fall from 0.062 (gap 0) to 5.7 × 10⁻⁴ (10 km) and 0 (15 km and above).

![P1](figures/p1_collision.png)

### Further figures

| | |
|---|---|
| ![N1](figures/n1_precision.png) | ![W1](figures/w1_walker_search.png) |
| ![G1](figures/g1_greedy_ablation.png) | ![A2](figures/a2_close_pairs.png) |
| ![B2](figures/b2_intra_30d.png) | ![B3](figures/b3_drift.png) |
| ![B4](figures/b4_initialisation.png) | |

### Greedy design

Rescoring every candidate against the whole population at every step costs O(K·N) per insertion. Keeping a running minimum per candidate over one fixed pool costs O(K) per insertion, which is 226× faster at equal pool size (K = 1,024: 0.09 s against 21 s) and lets the pool grow to K = 2¹⁸. That reaches 69.4 km in 6.8 s, against 49.4 km in 21 s for the resampling design at K = 1,024. A quasi-random R2 pool beats a uniform one at equal size (69.4 against 62.7 km). A test checks that the fast update chooses the same satellites as a brute-force greedy; where two candidates tie exactly, either may be chosen, so insertion order can differ between platforms while the set of satellites is identical.

### Benchmark

All-pairs screening, Apple M1 Pro (8 cores: 6 performance, 2 efficiency; 32 GB; macOS 27.0.1, arm64), CPU only, median of 15 runs, compile time excluded. Source: `results/bench.csv`.

| Pairs | NumPy f64 | JAX f64 | JAX f32 | JAX compile |
|---|---|---|---|---|
| 10⁴ | 6.9 M/s | 20.4 M/s | 36.7 M/s | 0.06 s |
| 10⁵ | 6.1 M/s | 25.3 M/s | 52.7 M/s | 0.06–0.07 s |
| 10⁶ | 5.8 M/s | 29.1 M/s | 56.7 M/s | 0.08–0.09 s |

Screening the 1,500-satellite configuration (1,124,250 pairs) in closed form takes 0.038 s in JAX float64 (0.023 s in float32, 0.17 s in NumPy); cascade propagates the same population for one orbit (5,739 s) with conjunction detection in 0.098 s (`results/bench_cascade.csv`). The two answer different questions: the closed form scores every pair over all time in one evaluation, cascade reports the conjunctions that occur along one orbit. The closed form's real advantage is that it scores satellites that do not exist yet, which makes the 393-million-evaluation greedy search (262,144 candidates against 1,500 satellites) possible.

## Reproduce

```bash
conda env create -f environment.yml      # cascade comes from conda-forge
conda activate orbitshare
pytest                                    # 194 tests, including brute-force and cascade cross-checks
bash experiments/run_all.sh               # every result and figure, about 90 minutes on an M1 Pro
```

Every scenario number lives in [`configs/scenario.toml`](configs/scenario.toml). The Walker parameters used by the walker rule come from `results/walker_best.json`, written by `experiments/walker_search.py`. The committed results were generated on the machine above; a full rerun on a different platform reproduces every count exactly and every other value to rounding (about 1 mm on a separation, 6 mm in the float32 error table), apart from timings and the insertion order of exactly tied greedy candidates. Without cascade (for example in CI) the cascade tests are skipped; `pip install -e ".[dev,experiments]"` installs everything else.

## Limitations

Circular orbits; fixed background; no drag (all satellites are identical, so drag mostly lowers the shell together); no station-keeping or avoidance manoeuvres; collision probabilities use one assumed isotropic uncertainty, not real covariances, and the cross-operator values depend on a model error fitted once against cascade. The closed form describes mean elements, so predictions near the threshold need a margin of about 20 km. The closed form describes mean motion: J2 short-period terms move each satellite by up to about 8 km radially, which is why cascade's closest approaches differ from the analytic ones by a few hundred metres (a designed 10.39 km pass is measured at 9.97–10.01 km on all 30 passes in a day). See the [technical note](notes/technical_note.pdf).

## Licence

MIT
