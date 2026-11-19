# slotscreen

Closed-form conjunction screening and greedy slot insertion for shared low-Earth-orbit shells, in JAX.

> **Headline result:** TODO, one sentence with a number, written last.

![CI](https://github.com/Yuv4n/slotscreen/actions/workflows/ci.yml/badge.svg)

## Problem

A new operator deploys satellites one at a time into a circular shell that another operator already occupies. Where should each new satellite go so that close approaches stay rare, both within the constellation and against the existing one, and how long does a good placement stay good once J2 makes the two populations drift?

## Approach

- **Screening.** Minimum separation between two satellites in circular orbits of equal radius has a closed form (Speckman, Lang and Boyce; restated with a second form by [Avendaño et al., 2020](https://arxiv.org/abs/2003.11970)). `slotscreen` implements both, vectorised with `jit` and `vmap`, and checks them against brute-force propagation.
- **Insertion rules.** Random, Walker lattice, Kronecker and Halton sequences, and greedy maximin against the existing population.
- **Validation.** Final configurations are propagated for 30 days with J2 in ESA's [cascade](https://github.com/esa/cascade).

## Results

| Exhibit | Finding |
| --- | --- |
| A1 minimum separation against N | TODO |
| A2 pairs under 5 km, intra and inter | TODO |
| B1 conjunctions per day over 30 days | TODO |
| B2 predicted against measured drift | TODO |

### Benchmark (T1)

Machine: TODO. CPU only. Median of 15 runs, JIT compile time excluded and listed separately.

| Pairs | NumPy f64 (pairs/s) | JAX f64 (pairs/s) | JAX f32 (pairs/s) | Compile (s) |
| --- | --- | --- | --- | --- |
| 10³ | | | | |
| 10⁴ | | | | |
| 10⁵ | | | | |
| 10⁶ | | | | |

## Reproduce

```bash
pip install -e ".[dev,experiments]"
pytest                                   # includes slow oracle tests
python experiments/exp_a_growth.py
python experiments/bench.py
python experiments/plotting.py
```

Experiment B needs cascade (`conda env create -f environment.yml`, or `pip install esa-cascade` on Linux):

```bash
python experiments/exp_b_drift.py --rule greedy_maximin
```

Every number comes from [`configs/scenario.toml`](configs/scenario.toml).

## Limitations

One shell, circular orbits, a fixed background, no collision probability. See the [technical note](notes/technical_note.pdf).

## Licence

MIT
