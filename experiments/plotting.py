"""Figures A1, A2, B1, B2 from results/*.csv into figures/.

Style: one finding per figure, stated in the title; units on every axis;
median line with a min-max band across seeds.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"


def _read(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return [r for r in csv.DictReader(f) if not r.get("rule", "").startswith("#")]


def _band(rows: list[dict[str, str]], y: str) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    by_rule: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_rule[r["rule"]][int(r["n"])].append(float(r[y]))
    out = {}
    for rule, series in by_rule.items():
        ns = np.array(sorted(series))
        vals = [series[n] for n in ns]
        out[rule] = (ns, np.array([np.median(v) for v in vals]), np.array([min(v) for v in vals]),
                     np.array([max(v) for v in vals]))
    return out


def figure_a1() -> None:
    rows = _read(RESULTS / "exp_a.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    for rule, (n, med, lo, hi) in _band(rows, "min_sep_m").items():
        ax.plot(n, med / 1e3, label=rule)
        ax.fill_between(n, lo / 1e3, hi / 1e3, alpha=0.2)
    ax.set_xlabel("Operator satellites placed")
    ax.set_ylabel("Minimum separation (km)")
    ax.set_yscale("log")
    ax.set_title("A1: TODO state the finding")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "a1_min_separation.png", dpi=200)


def figure_a2() -> None:
    """Two panels: intra_below and inter_below against n. TODO."""
    raise NotImplementedError


def figure_b1() -> None:
    """Conjunctions per day by rule, intra and inter, from exp_b_conj_<rule>.csv. TODO."""
    raise NotImplementedError


def figure_b2() -> None:
    """Measured mean-RAAN difference against slotscreen.drift prediction (dashed). TODO."""
    raise NotImplementedError


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    figure_a1()
