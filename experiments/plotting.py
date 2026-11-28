"""All figures, from results/*.csv into figures/*.png.

One finding per figure, stated in its title. Units on every axis. Each rule keeps
one colour and one marker shape across every figure, so identity never depends on
colour alone. Seeded rules: median line with a min-max band across seeds.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"

STYLE = {  # rule: (label, colour, marker)
    "walker": ("Walker (optimised)", "#257de0", "s"),
    "random": ("Random", "#f47230", "o"),
    "kronecker": ("Kronecker R2", "#00b894", "^"),
    "halton": ("Halton (2, 3)", "#f2a600", "D"),
    "greedy_maximin": ("Greedy maximin", "#ee7fac", "*"),
}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False,
})


def read(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


def band(rows: list[dict[str, str]], y: str, x: str = "n") -> dict[str, tuple[np.ndarray, ...]]:
    by: dict[str, dict[float, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["rule"]][float(r[x])].append(float(r[y]))
    out = {}
    for rule, series in by.items():
        xs = np.array(sorted(series))
        vals = [series[v] for v in xs]
        out[rule] = (xs, np.array([np.median(v) for v in vals]),
                     np.array([min(v) for v in vals]), np.array([max(v) for v in vals]))
    return out


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / name, bbox_inches="tight")
    plt.close(fig)


def figure_n1() -> None:
    rows = [r for r in read("numerics.csv") if r["geometry"] == "crossing"]
    fig, ax = plt.subplots(figsize=(7, 4))
    spec = {("asin", "float64"): ("#257de0", "-", "Half-angle (arcsin), float64"),
            ("asin", "float32"): ("#257de0", "--", "Half-angle (arcsin), float32"),
            ("acos", "float64"): ("#f47230", "-", "Arccos form, float64"),
            ("acos", "float32"): ("#f47230", "--", "Arccos form, float32")}
    for (form, dt), (col, ls, lab) in spec.items():
        sel = [r for r in rows if r["form"] == form and r["dtype"] == dt]
        x = np.array([float(r["true_m"]) for r in sel]) / 1e3
        y = np.maximum(np.array([float(r["abs_error_m"]) for r in sel]), 1e-9)
        ax.plot(x, y, ls, color=col, label=lab)
    ax.axvline(5, color=MUTED, lw=1, ls=":")
    ax.text(5.3, 2e-8, "5 km threshold", color=MUTED, fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("True minimum separation (km)")
    ax.set_ylabel("Absolute error (m)")
    ax.set_title("In float32 the arccos form errs by kilometres; the half-angle form by under a metre")
    ax.legend(fontsize=8.5, loc="center right")
    save(fig, "n1_precision.png")


def figure_w1() -> None:
    rows = read("walker_search.csv")
    best: dict[int, float] = {}
    for r in rows:
        p = int(r["planes"])
        best[p] = max(best.get(p, 0.0), float(r["own_min_km"]))
    chosen = json.loads((RESULTS / "walker_best.json").read_text())
    bg = read("walker_background.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
    ps = sorted(best)
    a1.plot(ps, [best[p] for p in ps], "-s", color="#257de0", ms=5)
    a1.plot([chosen["planes"]], [chosen["own_min_km"]], "o", ms=12, mfc="none", mec=INK, mew=1.5)
    a1.annotate(f"chosen: {chosen['planes']} planes, F = {chosen['phasing']}\n{chosen['own_min_km']:.1f} km",
                (chosen["planes"], chosen["own_min_km"]), xytext=(8, -38), textcoords="offset points",
                fontsize=8.5, color=INK)
    a1.set_xscale("log")
    a1.set_xlabel("Planes P (divisors of 1,000)")
    a1.set_ylabel("Best own min separation (km)")
    a1.set_title("Operator Walker: 200 planes gets within 1% of the best")
    f = [int(r["phasing"]) for r in bg]
    v = [float(r["min_sep_km"]) for r in bg]
    a2.bar(f, v, color=["#ec4647" if x == 0 else "#257de0" for x in v], width=0.7)
    a2.set_xlabel("Phasing F")
    a2.set_ylabel("Own min separation (km)")
    a2.set_title("Background 53°: 500/20/F — every odd F collides")
    a2.set_xticks(range(0, 20, 2))
    save(fig, "w1_walker_search.png")


def figure_g1() -> None:
    rows = read("ablate_greedy.csv")
    groups: dict[tuple[str, str], dict[int, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r["strategy"], r["pool"])][int(r["pool_size"])].append(r)
    spec = {("incremental", "kronecker"): ("#257de0", "-o", "Running minimum, R2 pool"),
            ("incremental", "uniform"): ("#00b894", "-^", "Running minimum, uniform pool"),
            ("resample", "kronecker"): ("#f47230", "-s", "Resample every step, R2 pool")}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for key, (col, fmt, lab) in spec.items():
        if key not in groups:
            continue
        ks = sorted(groups[key])
        sep = [np.median([min(float(r["own_min_km"]), float(r["cross_min_km"])) for r in groups[key][k]]) for k in ks]
        sec = [np.median([float(r["seconds"]) for r in groups[key][k]]) for k in ks]
        a1.plot(ks, sep, fmt, color=col, label=lab, ms=5)
        a2.plot(ks, sec, fmt, color=col, label=lab, ms=5)
    for a in (a1, a2):
        a.set_xscale("log", base=2)
        a.set_xlabel("Candidate pool size K")
    a1.set_ylabel("Final min separation, all pairs (km)")
    a1.set_title("Bigger pools help, with diminishing returns")
    a2.set_yscale("log")
    a2.set_ylabel("Wall time per fill (s)")
    t_fast = np.median([float(r["seconds"]) for r in groups[("incremental", "kronecker")][1024]])
    t_slow = np.median([float(r["seconds"]) for r in groups[("resample", "kronecker")][1024]])
    a2.set_title(f"At equal K = 1,024 the running minimum is {t_slow / t_fast:.0f}× faster")
    a1.legend(fontsize=8.5)
    save(fig, "g1_greedy_ablation.png")


def _rule_plot(ax: plt.Axes, data: dict[str, tuple[np.ndarray, ...]], scale: float = 1.0) -> None:
    for rule, (label, col, mk) in STYLE.items():
        if rule not in data:
            continue
        x, med, lo, hi = data[rule]
        ax.plot(x, med * scale, color=col, label=label, marker=mk, markevery=max(1, len(x) // 8), ms=6)
        if np.any(hi > lo):
            ax.fill_between(x, lo * scale, hi * scale, color=col, alpha=0.18, lw=0)


def figure_a1() -> None:
    rows = read("exp_a.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    _rule_plot(a1, band(rows, "own_min_km"))
    _rule_plot(a2, band(rows, "cross_min_km"))
    a1.set_title("Within the new constellation")
    a2.set_title("Against the existing operator")
    for a in (a1, a2):
        a.set_xlabel("Operator satellites placed")
        a.set_yscale("symlog", linthresh=1)
        a.axhline(5, color=MUTED, lw=1, ls=":")
    a1.set_ylabel("Minimum separation (km)")
    a2.legend(fontsize=8.5, loc="upper right")
    fig.suptitle("A1  Only greedy maximin keeps clear of the existing operator", x=0.01, ha="left", fontsize=11.5)
    save(fig, "a1_min_separation.png")


def figure_a2() -> None:
    rows = read("exp_a.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    _rule_plot(a1, band(rows, "intra_below_5km"))
    _rule_plot(a2, band(rows, "inter_below_5km"))
    a1.set_title("Pairs within the new constellation")
    a2.set_title("Pairs against the existing operator")
    for a in (a1, a2):
        a.set_xlabel("Operator satellites placed")
        a.set_yscale("symlog", linthresh=1)
    a1.set_ylabel("Pairs closer than 5 km")
    a2.legend(fontsize=8.5, loc="upper left")
    fig.suptitle("A2  Close pairs grow with N for every rule except greedy", x=0.01, ha="left", fontsize=11.5)
    save(fig, "a2_close_pairs.png")


def _b_series(name: str) -> list[dict[str, str]]:
    return [r for r in read(name) if float(r["hour"]) > 0]


def figure_b1() -> None:
    """First 48 hours, hourly bins: the placement advantage against the other operator expires."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for rule, (label, col, mk) in STYLE.items():
        path = RESULTS / f"exp_b_j2_1h_{rule}.csv"
        if not path.exists():
            continue
        rows = _b_series(path.name)
        h = [float(r["hour"]) for r in rows]
        a1.plot(h, [int(r["inter_pairs"]) for r in rows], color=col, marker=mk, ms=5, markevery=4, label=label)
        a2.plot(h, [int(r["intra_pairs"]) for r in rows], color=col, marker=mk, ms=5, markevery=4, label=label)
    a1.set_title("Against the existing operator")
    a2.set_title("Within the new constellation")
    for a in (a1, a2):
        a.set_xlabel("Hours after deployment")
        a.set_yscale("symlog", linthresh=1)
        a.set_xticks(range(0, 49, 6))
    a1.set_ylabel("Pairs closer than 5 km in that hour")
    a2.legend(fontsize=8.5, loc="center right")
    fig.suptitle("B1  Greedy's margin over the other operator lasts about two hours; "
                 "inside the constellation, good rules stay clean", x=0.01, ha="left", fontsize=11.5)
    save(fig, "b1_first_48h.png")


def figure_b2() -> None:
    """30 days, daily bins: intra-constellation conjunctions per rule."""
    fig, ax = plt.subplots(figsize=(7, 3.9))
    for rule, (label, col, mk) in STYLE.items():
        path = RESULTS / f"exp_b_j2_{rule}.csv"
        if not path.exists():
            continue
        rows = _b_series(path.name)
        ax.plot([float(r["hour"]) / 24 for r in rows], [int(r["intra_pairs"]) for r in rows],
                color=col, marker=mk, ms=5, markevery=3, label=label)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("Day")
    ax.set_ylabel("Pairs closer than 5 km that day")
    ax.set_title("B2  Within the constellation: three rules stay at zero for 30 days")
    ax.legend(fontsize=8.5, loc="center right")
    save(fig, "b2_intra_30d.png")


def figure_b3() -> None:
    """Measured relative drift between the operators against the J2 prediction."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from orbitshare import drift, scenario
    s = scenario.load()
    d_raan, d_u = drift.relative_drift(s.radius, s.operator.inclination, s.background.inclination)
    rows = _b_series("exp_b_j2_greedy_maximin.csv")
    days = np.array([float(r["hour"]) / 24 for r in rows])
    m_raan = np.array([float(r["raan_change_op_deg"]) - float(r["raan_change_bg_deg"]) for r in rows])
    m_u = np.array([float(r["u_extra_op_deg"]) - float(r["u_extra_bg_deg"]) for r in rows])
    fig, ax = plt.subplots(figsize=(7, 3.9))
    t = np.linspace(0, days.max(), 50)
    ax.plot(t, math.degrees(d_raan) * 86400 * t, "--", color="#257de0", lw=1.5, label="RAAN, J2 theory")
    ax.plot(days, m_raan, "o", color="#257de0", ms=5, label="RAAN, cascade")
    ax.plot(t, math.degrees(d_u) * 86400 * t, "--", color="#f47230", lw=1.5, label="Phase u, J2 theory")
    ax.plot(days, m_u, "s", color="#f47230", ms=5, label="Phase u, cascade")
    ax.set_xlabel("Day")
    ax.set_ylabel("70° operator minus 53° operator (degrees)")
    ax.set_title("B3  Relative drift between the operators matches J2 theory")
    ax.legend(fontsize=8.5)
    save(fig, "b3_drift.png")


def figure_b4() -> None:
    """Initialisation: equal osculating radius against equal mean semi-major axis (greedy, hourly)."""
    fig, ax = plt.subplots(figsize=(7, 3.9))
    for name, col, mk, lab in (("exp_b_j2_1h_greedy_maximin.csv", "#257de0", "o", "Equal mean semi-major axis"),
                               ("exp_b_j2_osculating_1h_greedy_maximin.csv", "#ec4647", "s",
                                "Equal starting radius (naive)")):
        if not (RESULTS / name).exists():
            continue
        rows = _b_series(name)
        ax.plot([float(r["hour"]) for r in rows], [int(r["intra_pairs"]) for r in rows],
                color=col, marker=mk, ms=5, markevery=4, label=lab)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel("Hours after deployment")
    ax.set_ylabel("Pairs closer than 5 km in that hour")
    ax.set_xticks(range(0, 49, 6))
    ax.set_title("B4  Within greedy's constellation: initialising by radius destroys it within hours")
    ax.legend(fontsize=8.5)
    save(fig, "b4_initialisation.png")


ALL = {"n1": figure_n1, "w1": figure_w1, "g1": figure_g1, "a1": figure_a1, "a2": figure_a2,
       "b1": figure_b1, "b2": figure_b2, "b3": figure_b3, "b4": figure_b4}

if __name__ == "__main__":
    import sys
    FIGURES.mkdir(exist_ok=True)
    for name in sys.argv[1:] or list(ALL):
        try:
            ALL[name]()
            print("wrote", name)
        except FileNotFoundError as e:
            print("skipped", name, "-", e)
