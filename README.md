# orbitshare

A JAX library that screens one million satellite pairs for conjunctions in 0.018 s on an Apple M1 Pro.

[![CI](https://github.com/Yuv4n/orbitshare/actions/workflows/ci.yml/badge.svg)](https://github.com/Yuv4n/orbitshare/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

![Close pairs with the other operator as 1,000 satellites are placed: random insertion reaches 163, greedy maximin stays at 0](docs/orbitshare_insertion.png)

*One seed per rule; the ten-seed medians are in [Experiment A](#experiment-a-static-growth). Regenerate with `python examples/insertion_figure.py`.*

## Highlights

- **Speed.** The closed-form screening is vectorised and compiled with `jit`: it covers 998,991 pairs in 0.0175 s in float32 and 0.0324 s in float64 on the CPU of an Apple M1 Pro, against 0.171 s for the NumPy float64 baseline (5.3x in float64, 9.8x for float32 against that baseline). JAX also targets GPUs, but only CPU timings are reported here ([Benchmark](#benchmark)).
- **Slot insertion.** Greedy maximin places 1,000 satellites beside an existing 500-satellite operator with no pair under 5 km at placement; random insertion leaves 163.
- **Simulation finding.** In simulation, phasing did not keep operators at different inclinations apart: the clearance of the greedy placement lasted 2.15 h in a cascade orbit simulation, because the two populations drift in phase under J2 ([Experiment B](#experiment-b-j2-drift-in-cascade)).

This is orbital mechanics in Python, using JAX for the numerics, and everything in it is simulation: no real satellite catalogue or tracking data is used.

## Summary

A new operator adds satellites one at a time to a 550 km shell that another operator already uses, and needs to choose where each goes so that close approaches stay rare.
A closed-form minimum separation for circular orbits makes a greedy maximin rule feasible; it keeps every satellite clear of all others at placement, and the clearance lasts within the new constellation but expires within hours against an operator at another inclination.
Separating the two operators by altitude removes the cross-operator conjunctions, provided the gap exceeds the threshold plus the radial excursion that J2 causes.

## Key results

- Greedy maximin places 1,000 satellites with a minimum separation of 69.4 km from each other and 69.5 km from the 500-satellite background, where random, Halton and Kronecker insertion leave over 160 pairs under 5 km ([Experiment A](#experiment-a-static-growth)).
- Against an operator at another inclination, that clearance lasts 2.15 h in cascade, because the two populations drift apart in phase at −7.32 °/day ([Experiment B](#experiment-b-j2-drift-in-cascade)).
- A radial gap of 20 km between the shells gives no cross-operator conjunction in 30 days ([Experiment C](#experiment-c-separated-shells)).
- Placing by predicted time to first conjunction delays the first one to 5.35 h in cascade, against 2.15 h for greedy ([Experiment D](#experiment-d-time-aware-insertion)).
- The half-angle closed form screens 57.1 million pairs per second in float32 on an Apple M1 Pro ([Benchmark](#benchmark)).

## Quick start

```bash
conda env create -f environment.yml      # cascade comes from conda-forge
conda activate orbitshare
pytest                                    # brute-force, independent-derivation and cascade checks
```

Screen a configuration (the 500-satellite background of the scenario):

```python
import jax, jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
from orbitshare import rules, scenario, screen
from orbitshare.separation import miss_distance

s = scenario.load()  # shell, threshold, background, operator
raan, m0 = rules.walker(s.background.total, s.background.planes, s.background.phasing)
alpha = screen.min_separation(raan, m0, jnp.full(raan.shape, s.background.inclination))  # rad
print(float(miss_distance(alpha, s.radius)) / 1e3, "km")  # closest approach over all time, any pair
```

Reproduce every result and figure with `bash experiments/run_all.sh` (see [Reproduce](#reproduce)).

## Problem

A new operator deploys satellites one at a time into a circular shell at 550 km altitude (radius 6,928 km) that another operator already occupies.
Each new satellite needs a right ascension of the ascending node Ω and an argument of latitude at epoch u (a point on a torus).
Two questions follow: where should each satellite go so that close approaches below a 5 km threshold stay rare, within the new constellation and against the existing one; and how long does a good placement stay good once Earth's oblateness (J2) acts.

The scenario is in [`configs/scenario.toml`](configs/scenario.toml): the existing operator is a Walker 53°: 500/20/2 constellation, and the new operator places up to 1,000 satellites at 70°.

## Method

- **Closed-form screening** (`orbitshare.separation`). For two circular orbits of equal radius the minimum separation over all time has a closed form ([Avendaño et al., 2021](https://arxiv.org/abs/2003.11970); Speckman, Lang and Boyce). `alpha_min_asin` is the half-angle form, used throughout; `alpha_min_acos` is the arccos form, kept for the numerics study. Both are vectorised with `jit` and checked against brute-force propagation and an independent dot-product derivation.
- **Insertion rules** (`orbitshare.rules`). Random; Walker lattice (planes and phasing searched); Kronecker R2 and Halton (2, 3) low-discrepancy sequences; greedy maximin, which places each satellite at the candidate of a fixed pool whose nearest neighbour is farthest, keeping a running minimum per candidate.
- **J2 drift** (`orbitshare.drift`). Secular rates of Ω and u for near-circular orbits, from the first-order averaged J2 potential.
- **Time-aware insertion** (`orbitshare.timeaware`). Evaluates the closed form along each cross pair's secular drift to find the time of its first conjunction, then takes candidates in order of that time subject to a minimum separation inside the new constellation.
- **Collision probability** (`orbitshare.collision`, `orbitshare.exposure`, `orbitshare.encounter`). The probability that the miss vector, uncertain by a Gaussian in the encounter plane, lies within the hard-body radius; the expected collisions of a drifting pair are integrated along its drift, optionally with the short-period displacement at each encounter.
- **Short-period displacement** (`orbitshare.shortperiod`). First-order J2 terms of a near-circular orbit and the mean eccentricity of an osculating-circular injection, mapped to a position.
- **Validation.** Final configurations are propagated in cascade with J2 from mean-element states (see the [glossary](#glossary)), for 48 hours at hourly resolution and for 30 days.

## Results

Scenario for Experiments A, B and E: shell at 550 km; background Walker 53°: 500/20/2; new operator 1,000 satellites at 70°; threshold 5 km. Medians over 10 seeds where a rule is seeded.

### Experiment A: static growth

Question: which insertion rule keeps the new constellation clear of itself and of the background at placement?
Setup: place 1,000 satellites with each rule and count pairs closer than 5 km (closed form, no propagation).

<!-- BEGIN table:exp_a -->
| Rule | Own min separation (km) | Min separation to existing (km) | Own pairs < 5 km | Pairs to existing < 5 km | Fill time (s) |
|---|---|---|---|---|---|
| Walker 1000/200/54 | 148.1 | 0.00 | 0 | 100 | < 0.01 |
| Random | 0.03 | 0.03 | 188 | 163 | < 0.01 |
| Kronecker R2 | 39.4 | 0.04 | 0 | 171 | < 0.01 |
| Halton (2, 3) | 0.02 | 0.01 | 236 | 163 | < 0.01 |
| **Greedy maximin** | **69.4** | **69.5** | **0** | **0** | **6.7** |
<!-- END table:exp_a -->

- Greedy maximin is the only rule with no close pair in either population. Walker is best for its own satellites but ignores the background: none of the 2,340 Walker configurations searched (every divisor of 1,000 as the number of planes, every phasing) leaves fewer than 100 of its satellites within 5 km of the background.
- Phasing can be unsafe. For the background 53°: 500/20/F, every odd F puts at least 250 pairs on exact collision courses (750 for F = 19), because opposite planes have ΔΩ = π and ΔM = 2π(F + 2k)/50 equals π only when F is odd. A test checks all twenty phasings.
- The half-angle form is needed in float32. The arccos form returns zero separation for true separations up to 1.6 km (same plane) and 2.9 km (crossing planes), with a worst error of 2929 m in the tested geometries; the half-angle form errs by up to 0.24 m (`results/numerics.csv`). Over arbitrary angle differences the worst float32 errors are 3.1 m and 3822 m (`results/numerics_random.csv`).

How far to trust this: exact in the closed-form model; no propagation, so no J2.

![A1](figures/a1_min_separation.png)

### Experiment B: J2 drift in cascade

Question: how long does each placement stay good under J2?
Setup: propagate each final configuration in cascade under J2 for 30 days from mean-element states and count pairs under 5 km per day.

<!-- BEGIN table:exp_b -->
| Rule | Intra pairs < 5 km per day, maximum | Intra, mean | Cross pairs < 5 km per day, mean (days 2–30) | First cross conjunction (cascade) |
|---|---|---|---|---|
| Walker 1000/200/54 | 0 | 0 | 2039 | < 1 min |
| Random | 177 | 169 | 2053 | < 1 min |
| Kronecker R2 | 0 | 0 | 2055 | < 1 min |
| Halton (2, 3) | 184 | 175 | 2043 | < 1 min |
| Greedy maximin | 0 | 0 | 2056 | 2.15 h |
<!-- END table:exp_b -->

- Within one constellation, placement lasts. Satellites sharing an inclination drift together; greedy, Walker and Kronecker keep zero close pairs for 30 days, also with J3, J4 and C22/S22 switched on (`results/exp_b_full_*.csv`).
- Against an operator at another inclination, phasing buys hours. The relative phase drifts at −7.317 °/day in cascade against −7.316 °/day from theory; the node drifts at −2.550 °/day at 70° and −4.492 °/day at 53° (theory −2.551 and −4.489). Greedy's first conjunction is at 2.15 h in cascade and 2.08 h in the analytic re-screen of cascade's states (5-minute grid). Each cross pair passes through ΔF = 0, where the closed form gives zero separation, once per relative cycle (about 49 days here), so no initial placement avoids it.
- Initial conditions matter as much as the rule. Starting every satellite at the same osculating radius gives mean semi-major axes that differ by up to ±8.4 km, which drifts satellites along-track at up to about 20 °/day; greedy's own constellation then has close pairs within two hours. Matching mean elements leaves a residual under 0.3 m, measured with independent multi-orbit averages.

How far to trust this: cascade with J2 (and, as a check, J3, J4, C22/S22), no drag, one realisation per rule (seed 0).

![B1](figures/b1_first_48h.png)

### Experiment C: separated shells

Question: does a radial gap between the operators remove cross-operator conjunctions, and how large must it be?
Setup: keep the greedy angular placement, raise the operator's shell by each gap above the background shell, and run 30 days in cascade under J2.

<!-- BEGIN table:exp_c -->
| Gap | Smallest radial clearance | Closest cross approach | Cross pairs < 5 km in 30 days | First conjunction | Expected collisions, σ = 100 m (95% interval) |
|---|---|---|---|---|---|
| 0 km | -14.5 km | 0.02 km | 61,788 | 2.15 h | 0.062 (0.05–0.075) |
| 5 km | -9.4 km | 0.04 km | 24,927 | 1.34 h | 0.02 (0.013–0.027) |
| 10 km | -4.4 km | 0.18 km | 4,242 | 1.36 h | 0.00057 (4.4e-05–0.0013) |
| 15 km | 0.6 km | 3.68 km | 52 | 8.8 days | 0 |
| 20 km | 5.6 km | 8.48 km | 0 | none | 0 |
| 25 km | 10.6 km | 13.52 km | 0 | none | 0 |
| 30 km | 15.7 km | 18.58 km | 0 | none | 0 |
<!-- END table:exp_c -->

- Two circular orbits of radii r₁ and r₂ cannot come closer than |r₁ − r₂| (the bound is attained; checked on 200 random orbit pairs to 3 nm), so a gap above the threshold forbids conjunctions in the mean-element model.
- J2 makes the shells wobble radially, so at zero gap they overlap radially by 14.5 km (the "radial overlap" of the [glossary](#glossary)). The gap must exceed the threshold plus that overlap, about 19.5 km; the smallest tested gap with no conjunction in 30 days is 20 km.
- Within the new constellation nothing changes: zero close pairs at every gap.

How far to trust this: one angular placement, operator raised above the background only, 30 days, J2 only.

![S1](figures/s1_shells.png)

### Experiment D: time-aware insertion

Question: can placement delay the first cross-operator conjunction?
Setup: score each of 2¹⁸ candidates by its predicted time to first conjunction along the secular drift, take candidates in order of that time subject to a minimum own separation, and measure the first conjunction in cascade. The prediction screens at the 5 km threshold plus a margin, because the closed form describes mean elements; the margin was calibrated in cascade at an own clearance of 40 km:

<!-- BEGIN table:exp_d_calibration -->
| Screening margin | Predicted first conjunction | Cascade first conjunction |
|---|---|---|
| 0 km | 6.7 h | 0.13 h |
| 10 km | 6.1 h | 0.43 h |
| 20 km | 5.4 h | 5.33 h |
| 30 km | 4.4 h | 4.45 h |
<!-- END table:exp_d_calibration -->

The margin can also be derived without cascade. The short-period displacement of the previous section, sampled over random pairs and times for the committed configuration, has a relative length of 18.5 km at its 90th percentile and 21.0 km at its 95th (`results/margin_derived.csv`), so the calibrated 20 km lies between the two. The 20 km margin is used from here on. The calibration and the first results table below use the same scenario (background 53°, operator 70°), so the match at 20 km there is in-sample.

<!-- BEGIN table:exp_d -->
| Rule | Own min separation (km) | Predicted first conjunction (25 km screen) | Cascade first conjunction (5 km) |
|---|---|---|---|
| Greedy maximin | 69.4 | 1.6 h | 2.15 h |
| Time-aware, 30 km clearance | 30.4 | 5.4 h | 5.67 h |
| Time-aware, 50 km clearance | 50.9 | 5.4 h | 5.35 h |
| Time-aware, 69 km clearance | 69.4 | 3.9 h | 3.79 h |
<!-- END table:exp_d -->

- At 50 km own clearance, time-aware placement delays the first cross-operator conjunction from 2.15 h to 5.35 h; at greedy's own 69 km clearance it delays it to 3.79 h. The 50 km placement has zero own-constellation pairs for 30 days.
- The gain is hours, not days. After hour 12 both placements see the same rate of cross conjunctions, because a time-aware satellite starts about 25 km from the background rather than 69 km.
- Greedy's predicted time depends on the threshold used: 1.6 h at the 25 km screen and 2.2 h at 5 km, against 2.15 h in cascade.
- Own clearances of 20 km or less were not safe in cascade: intra-constellation conjunctions appeared within an hour.

Held out: the margin (20 km) and the own clearance (50 km) were then fixed and the rule was run on two scenarios that played no part in the calibration (`[time_aware.holdout]` in the configuration), keeping the 550 km shell, the Walker 500/20/2 background and the 5 km threshold:

<!-- BEGIN table:exp_d_holdout -->
| Background / operator | Rule | Own min separation (km) | Predicted (25 km screen) | Predicted (5 km) | Cascade first conjunction | Screened prediction against cascade |
|---|---|---|---|---|---|---|
| 45° / 70° | Greedy maximin | 70.9 | 1.00 h | 1.40 h | 1.27 h | -21% |
| 45° / 70° | Time-aware, 50 km clearance | 50.7 | 5.00 h | 5.00 h | 6.03 h | -17% |
| 53° / 97.6° | Greedy maximin | 60.0 | 1.03 h | 1.54 h | 1.29 h | -21% |
| 53° / 97.6° | Time-aware, 50 km clearance | 50.0 | 4.10 h | 4.31 h | 4.55 h | -10% |
<!-- END table:exp_d_holdout -->

- The time-aware prediction is earlier than cascade by 17% in the 45° scenario and by 10% in the sun-synchronous one, so it is conservative and within 20% in both. The margin transfers to these two scenarios at that accuracy.
- Time-aware placement delays the first cross-operator conjunction by 4.7× in the 45° scenario (6.03 h against 1.27 h for greedy) and by 3.5× in the sun-synchronous one (4.55 h against 1.29 h for greedy).
- The three greedy numbers answer different questions. The screened prediction (1.6 h in the calibration scenario) is the first approach within 25 km; the 5 km prediction (2.2 h) is the first approach within 5 km, which is what cascade counts (2.15 h). The screened value is earlier by construction, because a pair comes within 25 km before it comes within 5 km. At the 5 km threshold the prediction is within 1% of cascade in the calibration scenario and late by 10% and 19% in the held-out ones (1.40 h and 1.54 h against 1.27 h and 1.29 h).

How far to trust this: calibrated on one scenario, tested on two others with a different inclination; one placement per scenario. Predictions are for the mean-element model.

![T1](figures/t1_time_aware.png)

### Short-period displacement

Question: how far is a real satellite from the mean-element circular orbit that the closed form assumes, and does a first-order J2 correction account for it?
Setup: `orbitshare.shortperiod` implements the first-order short-period terms and the mean eccentricity that osculating-circular injection leaves (derivation in the technical note). 50 satellites (25 at 70°, 25 at 53°) start on osculating circles at the mean-element-matched radius and are propagated in cascade for one day; their positions are compared every 10 minutes with the uncorrected circular model and with the corrected one.

<!-- BEGIN table:shortperiod -->
| Inclination | Model | RMS error (km) | 95th percentile (km) | Maximum (km) | RMS reduction |
|---|---|---|---|---|---|
| 70° | uncorrected | 11.19 | 20.24 | 23.72 |  |
| 70° | corrected | 0.58 | 1.45 | 2.23 | 19.3× |
| 53° | uncorrected | 8.00 | 12.93 | 15.07 |  |
| 53° | corrected | 0.38 | 0.82 | 1.14 | 21.3× |
| both | uncorrected | 9.73 | 17.70 | 23.72 |  |
| both | corrected | 0.49 | 1.14 | 2.23 | 19.9× |
<!-- END table:shortperiod -->

- The correction reduces the RMS position error over both inclinations from 9.73 km to 0.49 km (19.9×) and the maximum from 23.72 km to 2.23 km. The remaining error grows with time (second-order J2 and the error of the secular rates).
- Most of the displacement is not the 2n periodic term. Injection on an osculating circle leaves a mean eccentricity vector of the order of 10⁻³, which displaces the satellite by several kilometres along and across the track (the "mean eccentricity" of the glossary).
- At pair level, for the 40 within-constellation pairs that the closed form puts closest, the median difference between the corrected closest approach and cascade's is 19 m, against 5.09 km for the closed form (`results/shortperiod_pairs.csv`).
- Displacements are only weakly shared between satellites at one inclination. The rms relative displacement of the closest pairs is 1.21 times the rms displacement of one satellite, against 1.57 for random pairs and 1.41 for independent displacements; the implied correlation is about 0.27 for the closest pairs. The hypothesis that the within-constellation overstatement of the plain closed form comes from shared displacement is therefore only weakly supported (`results/shortperiod_shared.csv`).

How far to trust this: first order in J2, one day, one seed of 50 satellites, injection on osculating circles at 550 km. Other injection choices change the mean eccentricity and so the size of the displacement.

### Experiment E: collision-probability indicators

Question: does a probability ranking differ from a count of pairs under the threshold, and can it be computed without propagation?
Setup: assume an isotropic position uncertainty σ = 100 m and a hard-body radius of 5 m, then compute expected collisions in 30 days in closed form, in closed form with the short-period displacement, and from the conjunctions cascade detects within 20 km. Cascade intervals are bootstrap percentiles over detected events (10,000 resamples, fixed seed).

<!-- BEGIN table:exp_e -->
| Rule | Within: closed form | Within: corrected | Within: cascade (95% interval) | Against existing: closed form | Against existing: corrected | Against existing: fitted model error (comparison) | Against existing: cascade (95% interval) |
|---|---|---|---|---|---|---|---|
| Random | 11.4 | 1.08 | 1.1 (1–1.2) | 4.58 | 0.0663 | 0.0619 | 0.068 (0.056–0.082) |
| Walker 1000/200/54 | 0 | 0 | 0 | 4.58 | 0.066 | 0.0623 | 0.073 (0.059–0.087) |
| Kronecker R2 | 0 | 0 | 0 | 4.58 | 0.0647 | 0.0619 | 0.07 (0.057–0.083) |
| Halton (2, 3) | 6.49 | 0.0867 | 0.18 (0.16–0.2) | 4.58 | 0.0649 | 0.0619 | 0.066 (0.053–0.079) |
| Greedy maximin | 0 | 0 | 0 | 4.58 | 0.0664 | 0.062 | 0.062 (0.05–0.075) |
| Time-aware, 50 km clearance | 0 | 0 | 0 | 4.56 | 0.0656 | 0.0616 | 0.08 (0.067–0.095) |
<!-- END table:exp_e -->

- Inside a constellation, probability separates the same rules that a count separates and weights them by closeness: for random placement 15 pairs exceed a per-encounter probability of 10⁻⁴, for Halton 7, for the rest none.
- Against the other operator all placements are alike, as the phase sweep implies: the along-drift integral and the phase average agree (4.58), and the cascade intervals overlap.
- The plain closed form overstates by one to two orders of magnitude (11.4 against 1.1 for random placement within the constellation; 4.58 against 0.062 for greedy against the existing operator).
- With the short-period displacement and no fitted term, the cross-operator value lies inside the cascade interval for 5 of the 6 placements (0.066 for greedy, interval 0.050–0.075). The exception is time-aware, 0.066 against 0.067–0.095.
- Within the constellation the corrected value for random placement, 1.08, lies inside the cascade interval 1.04–1.17; for Halton it is 0.087 against 0.16–0.20, low by a factor of about 2.
- The fitted model error (the "fitted model error" of the glossary, 7.4 km) is kept in the table as a comparison. It reproduces the cross-operator values at σ = 100 m but, unlike the derived correction, cannot be applied within a constellation (11.4 becomes no better).

Sensitivity to σ (30 days; zeros omitted):

<!-- BEGIN table:exp_e_sigma -->
| Rule | Pairs | σ (m) | Corrected (30 days) | Cascade (95% interval) | Corrected inside interval |
|---|---|---|---|---|---|
| Random | Against existing | 10 | 0.0644 | 0.14 (0.013–0.32) | yes |
| Random | Within | 10 | 0.0199 | 0.027 (0.02–0.034) | no |
| Random | Against existing | 100 | 0.0663 | 0.068 (0.056–0.082) | yes |
| Random | Within | 100 | 1.08 | 1.1 (1–1.2) | yes |
| Random | Against existing | 1000 | 0.0659 | 0.069 (0.068–0.07) | no |
| Random | Within | 1000 | 0.16 | 0.16 (0.16–0.16) | yes |
| Greedy maximin | Against existing | 10 | 0.0667 | 0.038 (1.4e-05–0.1) | yes |
| Greedy maximin | Against existing | 100 | 0.0664 | 0.062 (0.05–0.075) | yes |
| Greedy maximin | Against existing | 1000 | 0.0656 | 0.069 (0.068–0.071) | no |
<!-- END table:exp_e_sigma -->

- At σ = 10 m the cascade interval spans more than an order of magnitude, because the sum rests on a handful of events; the corrected cross-operator value is inside it. Within the constellation at σ = 10 m the corrected value (0.0199) is just below the interval (0.020–0.034).
- At σ = 1 km the cascade intervals are narrow and the corrected cross-operator value is 4–5% below them.
- At σ = 10 m, extending the horizon to 60 days (`results/exp_e_collision_60d.csv`, `results/exp_e_sigma_60d.csv`, about 4 minutes for two rules) leaves the cascade interval wide.

How far to trust this: σ and the hard-body radius are assumed. Cascade sums are single realisations of one placement each, and the intervals reflect which events occurred, not other seeds or initial phases. The corrected model is first order in J2 and rests on the validation above.

![P1](figures/p1_collision.png)

### Greedy design

Rescoring every candidate against the whole population at every step costs O(K·N) per insertion. Keeping a running minimum per candidate over one fixed pool costs O(K), which is 228× faster at equal pool size (K = 1,024: 0.09 s against 21 s) and lets the pool grow to K = 2¹⁸. That reaches 69.4 km in 6.9 s, against 49.4 km in 21 s for the resampling design at K = 1,024. A quasi-random R2 pool beats a uniform one at equal size (69.4 against 62.7 km). A test checks that the fast update chooses the same satellites as a brute-force greedy; where two candidates tie exactly, either may be chosen, so insertion order can differ between platforms while the set is identical.

### Benchmark

All-pairs screening on an Apple M1 Pro (8 cores, 32 GB, macOS 27.0.1, arm64), CPU only, median of 15 runs, compile time excluded (`results/bench.csv`).

<!-- BEGIN table:bench -->
| Pairs | NumPy f64 | JAX f64 | JAX f32 | JAX compile |
|---|---|---|---|---|
| 10⁴ | 6.9 M/s | 21.0 M/s | 35.5 M/s | 0.06 s |
| 10⁵ | 6.1 M/s | 25.2 M/s | 52.4 M/s | 0.06–0.07 s |
| 10⁶ | 5.9 M/s | 30.8 M/s | 57.1 M/s | 0.08–0.09 s |
<!-- END table:bench -->

Screening the 1,500-satellite configuration (1,124,250 pairs) takes 0.035 s in JAX float64; cascade propagates the same population for one orbit with conjunction detection in 0.096 s (`results/bench_cascade.csv`). The two answer different questions: the closed form scores every pair over all time, cascade reports the conjunctions along one orbit. The closed form can also score satellites that do not exist yet, which makes the 393-million-evaluation greedy search possible.

## Validation

| Check | Against | Where |
|---|---|---|
| Closed form | brute-force propagation over 100+ configurations | `tests/test_separation.py`, `tests/test_oracle.py` |
| Half-angle form | independent dot-product (arccos) derivation | `tests/test_separation.py` |
| Float32 behaviour | float64 reference, head-on and random angles | `tests/test_numerics.py`, `results/numerics*.csv` |
| Fast greedy | brute-force greedy | `tests/test_rules.py` |
| Drift rates | cascade, 10 days | `tests/test_cascade_integration.py` |
| Designed encounter | cascade closest approach | `tests/test_cascade_integration.py` |
| Probability of collision | scipy non-central χ², adaptive quadrature, Monte Carlo | `tests/test_collision.py` |
| Expected collisions along drift | direct time integration; phase average | `tests/test_exposure.py` |
| Time to first conjunction | fine-grid brute force; cascade | `tests/test_timeaware.py`, `results/calibrate_margin.csv` |
| Every number in this README | `results/*.csv` | `tests/test_claims.py` |

Cascade tests are skipped where cascade is not installed (CI installs only the pip dependencies).

## Public API

Angles are in radians, lengths in metres and times in seconds unless stated. Functions broadcast over arrays unless noted.

| Function | Description |
|---|---|
| `separation.alpha_min_asin(d_raan, d_m0, i1, i2)` | Minimum angular separation (rad) over all time of two equal-radius circular orbits, half-angle form. Differences are first minus second. |
| `separation.alpha_min_acos(...)` | The arccos form; ill-conditioned for small separations in float32. |
| `separation.alpha_min_asin_np(...)` | NumPy twin of the half-angle form. |
| `separation.miss_distance(alpha, radius)` | Chord length (m) for an angular separation on a shell of this radius (m). |
| `screen.pairwise_alpha(raan, m0, inc)` | (N, N) matrix of minimum separations (rad), diagonal +inf. |
| `screen.min_separation(raan, m0, inc)` | Smallest separation (rad) over distinct pairs. |
| `screen.count_below(alpha_matrix, threshold_angle)` | Number of distinct pairs under the threshold angle (rad). |
| `screen.candidate_scores(...)` | Each candidate's minimum separation (rad) from a population. |
| `rules.walker(total, planes, phasing)` | Walker lattice in van der Corput order; returns (raan, m0). |
| `rules.random_uniform(key, n)`, `rules.kronecker(n, shift)`, `rules.halton(n, bases, skip)` | Other insertion rules; return (raan, m0), each in [0, 2π). |
| `rules.greedy_maximin(key, n, inc, background, pool_size, pool, strategy)` | Greedy maximin insertion at inclination `inc` (rad) beside a `Population`. |
| `drift.nodal_rate(a, inc)`, `drift.argument_of_latitude_rate(a, inc)` | Secular J2 rates (rad/s) for a circular orbit of semi-major axis `a` (m). |
| `drift.relative_drift(a, inc1, inc2)` | (d_raan rate, d_u rate) of orbit 1 relative to orbit 2 (rad/s). |
| `timeaware.first_conjunction_times(...)` | Seconds until each candidate first comes within a threshold angle of the background along the secular drift, on a grid; capped at the horizon. |
| `timeaware.greedy_time_aware(...)` | Place n satellites in order of that time, subject to an own-separation angle (rad). |
| `collision.pc_isotropic(miss, sigma, hbr)` | Small-disc probability of collision; lengths in m. |
| `collision.pc_small_hbr`, `collision.pc_disc` | Anisotropic small-disc form; quadrature for larger discs. |
| `collision.phase_averaged_pc(k, sigma, hbr, radius)` | Per-encounter probability averaged over a sweeping pair's relative phase. |
| `collision.effective_sigma(sigma, model_sigma)` | σ widened by a model error, both in m. |
| `exposure.expected_collisions(...)` | Expected collisions per pair in a time window along the secular drift; requires a monotone relative phase. |
| `exposure.expected_collisions_displaced(mean1, mean2, sigma, hbr, t_start, t_end)` | The same with the short-period displacement of each satellite at the encounter point (mean elements of `shortperiod`). |
| `shortperiod.from_osculating_circular(raan, u, inc, radius)` | Mean elements (a `Mean`) of satellites injected on osculating circles; angles in rad, `radius` in m. |
| `shortperiod.advance(mean, t)`, `shortperiod.position(mean)` | Mean elements `t` seconds later with the secular rates; inertial position (m) including the displacement. |
| `shortperiod.periodic_displacement(u, inc, a)` | Zero-mean short-period displacement (x, y, z) in m along radial, along-track and normal axes. |
| `encounter.true_miss(mean1, mean2, branch, corrected)` | Closest-approach distance (m) and vector of two satellites, with or without the displacement. |
| `scenario.load(path)` | The scenario of `configs/scenario.toml` as a frozen dataclass in SI units. |

Domain of validity: circular orbits of one radius (separation, screening), secular rates for e = 0, small hard-body radius against σ (`pc_isotropic`).

## Reproduce

```bash
conda env create -f environment.yml
conda activate orbitshare
pytest
bash experiments/run_all.sh               # every result and figure; the log is results/run_all.log
python experiments/make_tables.py         # rewrites the tables of this README from results/*.csv
python examples/insertion_figure.py      # docs/orbitshare_insertion.png, the figure at the top
python examples/docs_images.py            # docs/orbitshare_scaling.png and the social preview image
```

The committed results were generated on the machine named under [Benchmark](#benchmark). A rerun on another platform reproduces every count exactly and every other value to rounding (about 1 mm on a separation, 6 mm in the float32 error table), apart from timings and the insertion order of exactly tied greedy candidates. `tests/test_claims.py` fails if a number in this README differs from the data.

## Glossary

- **Ω, u.** Right ascension of the ascending node and argument of latitude at epoch (rad). ΔΩ and Δu are the first satellite minus the second.
- **α.** Minimum angular separation of two orbits over all time (rad); the miss distance on a shell of radius R is 2R sin(α/2).
- **ΔF.** Relative phase of a pair, Δu − 2φ(ΔΩ); α is zero when ΔF = 0 modulo 2π.
- **Threshold.** The 5 km closest-approach distance below which a pair counts as in conjunction.
- **Mean elements.** Orbital elements averaged over one revolution, which removes J2 short-period terms. Cascade runs start from states whose mean semi-major axis equals the shell radius.
- **Mean semi-major-axis offset (8.4 km).** The spread in mean semi-major axis, up to ±8.4 km at 70° and 550 km, when satellites start at equal osculating radius instead of equal mean elements.
- **Radial overlap (14.5 km).** The amount by which the 70° and 53° populations overlap in radius at zero gap, from the smallest radial clearance in Experiment C.
- **Short-period displacement.** The difference between a satellite's true position and the position on its mean-element circular orbit, as `orbitshare.shortperiod` computes it: the sum of the mean radius offset, the 2n periodic terms and the effect of the mean eccentricity. Its length is 10.5 km (median) and 21.0 km (95th percentile) between two satellites of the committed configuration (`results/margin_derived.csv`), and 5.09 km (median) between the closed-form and the cascade closest approach for the 40 closest within-constellation pairs.
- **Mean eccentricity.** The eccentricity vector of the mean orbit. A satellite injected on an osculating circle has osculating eccentricity zero, so its mean eccentricity is minus the forced one, of the order of 10⁻³; it rotates at the apsidal rate and is the main contributor to the radial overlap and to the short-period displacement.
- **Screening margin (20 km).** Distance added to the threshold when predicting conjunctions in the time-aware rule; calibrated in cascade.
- **Fitted model error (7.4 km).** Standard deviation added in quadrature to σ for cross-operator collision probabilities; fitted once on greedy at σ = 100 m. Kept only as a comparison to the derived correction.
- **σ, hard-body radius.** Combined position uncertainty (100 m, isotropic, assumed) and combined hard-body radius (5 m, assumed) used for every collision probability.
- **Pc.** Probability of collision: the mass of the encounter-plane Gaussian inside the hard-body disc.

## Limitations

- Circular orbits at one radius per shell; eccentricity is outside the closed form.
- One fixed background operator, with no orbit-raising traffic, station keeping or avoidance manoeuvres.
- No drag. All satellites are identical, so drag lowers the shell together. Cascade's drag term needs a ballistic coefficient (BSTAR) per object and uses an atmosphere fitted to NRLMSISE00 with simulation time zero at 1 January 2000, near a solar maximum. No coefficient with a source for a 550 km satellite near solar mean activity was chosen, so no drag case was run and the scenario file has no drag setting.
- Mean-element predictions are off by the short-period displacement, so predictions near the threshold need the screening margin, which was calibrated on one scenario. The displacement model is first order in J2 and was validated for one day, at two inclinations, for injection on osculating circles.
- Collision probabilities use one assumed isotropic uncertainty, not real covariances. Cascade intervals are bootstrap intervals over events and do not include variation between seeds.
- Cascade results are for one seed per rule; only Experiment A is averaged over seeds.

## Licence

MIT
