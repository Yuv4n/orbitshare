# Changelog

All notable changes to this project are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.3.0] - 2026-11-28

### Changed
- The project and package are renamed from `orbitshare` to `leoshells`, to describe what it now covers (screening,
  insertion, drift, short-period displacement and collision probability for shared LEO shells). Import
  `leoshells` instead of `orbitshare`; the repository URL, the conda environment name and the package metadata
  changed with it. No computation changed.

## [1.2.0] - 2026-11-28

### Added
- `experiments/make_tables.py` builds every results table of the README from `results/*.csv`.
- `tests/test_claims.py` checks the README tables and prose numbers against the data.
- `results/run_all.log`: the log, with per-step timings, of a complete run of `experiments/run_all.sh`.
- `CHANGELOG.md`, a glossary and a public API table in the README.

- 95% bootstrap intervals (over detected events, 10,000 resamples, fixed seed) on every expected-collision sum from
  cascade, and a 60-day extension for the small-uncertainty comparison.
- Experiment D held out: the fixed 20 km screening margin tested on a 45°/70° and a 53°/97.6° scenario
  (`[time_aware.holdout]`), `results/exp_d_holdout.csv`.

- `orbitshare.shortperiod`: first-order J2 short-period terms and the mean eccentricity of osculating-circular
  injection, validated against cascade (`results/shortperiod_validation.csv`, one-day RMS position error 9.73 km to
  0.49 km), with `orbitshare.encounter` (encounter geometry with and without the displacement) and
  `exposure.expected_collisions_displaced`.
- Experiment E recomputed with the derived correction (`results/exp_e_collision_v2.csv`), a pair-level comparison
  with cascade, a test of the shared-displacement explanation, and a derivation of the screening margin
  (`results/margin_derived.csv`).

### Removed
- The unused `drag` setting of the scenario file. Cascade's drag needs a ballistic coefficient and an atmosphere
  epoch that no source justifies for this case, so no drag run was made.

### Changed
- The fitted model error of Experiment E is kept only as a comparison; the headline uses the derived correction.
- README restructured: summary, key results, quick start, per-experiment question, setup, table, findings and
  trust statement, validation, API, glossary, limitations.
- Docstrings of public functions state units and domain of validity.
- LaTeX build artefacts are no longer tracked.

## [1.1.0] - 2026-11-28

### Added
- `orbitshare.collision`: probability of collision for a Gaussian encounter, small-disc form and quadrature,
  phase-averaged probability for a sweeping pair, and a model-error widening of the uncertainty.
- `orbitshare.exposure`: expected collisions of a drifting pair integrated along its secular drift.
- `orbitshare.timeaware`: time to first conjunction along the secular drift and a greedy rule that maximises it.
- Experiment C (separated shells), Experiment D (time-aware insertion, with a screening-margin calibration against
  cascade) and Experiment E (collision-probability indicators).
- A cascade test that a designed 70°/53° pair meets when the secular drift model says it does.
- Scenario sections `[collision]`, `[shells]` and `[time_aware]`.

## [1.0.0] - 2026-11-28

### Added
- Closed-form minimum separation of two equal-radius circular orbits (half-angle and arccos forms), a brute-force
  oracle, vectorised screening and secular J2 rates.
- Insertion rules: random, Walker, Kronecker R2, Halton and greedy maximin with an incremental update.
- Experiments A and B, a random-angle float32 sweep, time-to-first-conjunction and cascade benchmark scripts.
- Validation in cascade: drift rates, mean-element initialisation and a designed closest approach.

### Fixed
- The separation `k` factor is evaluated as a hypot, so nearly head-on counter-rotating planes stay accurate in
  float32 (an error of up to 3.4 km for colliding pairs before).
- The screening threshold is converted as a chord angle, not an arc.
- A test hook that turned `NotImplementedError` into a skip was removed.

### Changed
- The package was renamed to `orbitshare`; results were regenerated on an Apple M1 Pro; the README and technical
  note were corrected against verified results.
