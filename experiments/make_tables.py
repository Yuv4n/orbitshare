"""Build every README results table, and the scalar values quoted in prose, from results/*.csv.

`tables()` returns {name: Markdown}; `values()` returns {key: float}. Running the script writes
each table to results/tables/<name>.md and replaces the block between the markers

    <!-- BEGIN table:<name> -->  ...  <!-- END table:<name> -->

in README.md, so the README cannot drift from the data. tests/test_claims.py checks that it has
not, and that every prose number matches `values()`.

Needs only the standard library; no propagation, no plotting.
Run: python experiments/make_tables.py
"""

from __future__ import annotations

import csv
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
README = ROOT / "README.md"

LABEL = {
    "walker": "Walker 1000/200/54",
    "random": "Random",
    "kronecker": "Kronecker R2",
    "halton": "Halton (2, 3)",
    "greedy_maximin": "Greedy maximin",
}
ORDER = ["walker", "random", "kronecker", "halton", "greedy_maximin"]
B_LABEL = {**LABEL, "time_aware_50km": "Time-aware, 50 km clearance"}


def read(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def med(rows: list[dict[str, str]], key: str) -> float:
    return statistics.median(float(r[key]) for r in rows)


def fmt_time(s: float) -> str:
    if s < 0.01:
        return "< 0.01"
    return f"{s:.2f}" if s < 1 else f"{s:.1f}"


def km(x: float) -> str:
    """Kilometres to one decimal, or two below 1 km so that small separations stay visible."""
    return f"{x:.2f}" if abs(x) < 1 else f"{x:.1f}"


def ci(x: float, lo: float, hi: float) -> str:
    """A value with its 95% interval, e.g. 0.068 (0.056–0.082); an exact zero stays '0'."""
    return "0" if hi == 0 else f"{x:.2g} ({lo:.2g}–{hi:.2g})"


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def _n1000(rule: str) -> list[dict[str, str]]:
    return [r for r in read("exp_a.csv") if r["rule"] == rule and int(r["n"]) == 1000]


def _timing(rule: str) -> float:
    return statistics.median(
        float(r["seconds_including_compile"]) for r in read("exp_a_timing.csv") if r["rule"] == rule
    )


def _b(rule: str, name: str = "exp_b_j2_{}.csv") -> list[dict[str, str]]:
    return [r for r in read(name.format(rule)) if float(r["hour"]) > 0]


def _bench() -> dict[tuple[int, str], float]:
    return {(int(r["pairs"]), r["backend"]): float(r["pairs_per_s"]) for r in read("bench.csv")}


def _compile_range(pairs: int) -> str:
    c = [float(r["compile_s"]) for r in read("bench.csv") if int(r["pairs"]) == pairs and r["compile_s"]]
    lo, hi = min(c), max(c)
    return f"{lo:.2f}" if f"{lo:.2f}" == f"{hi:.2f}" else f"{lo:.2f}–{hi:.2f}"


def _first(name: str, rule: str, key: str = "inter_cascade_first_h") -> float:
    return float(next(r for r in read(name) if r["rule"] == rule)[key])


def values() -> dict[str, float]:
    v: dict[str, float] = {}
    for rule in ORDER:
        rows = _n1000(rule)
        v[f"a_{rule}_own_km"] = med(rows, "own_min_km")
        v[f"a_{rule}_cross_km"] = med(rows, "cross_min_km")
        v[f"a_{rule}_intra5"] = med(rows, "intra_below_5km")
        v[f"a_{rule}_inter5"] = med(rows, "inter_below_5km")
    v["first_greedy_h"] = _first("first_conjunction.csv", "greedy_maximin")
    v["first_greedy_analytic_h"] = _first("first_conjunction.csv", "greedy_maximin", "inter_analytic_first_h")
    g = _b("greedy_maximin")
    days = float(g[-1]["hour"]) / 24
    v["drift_u_deg_per_day"] = (float(g[-1]["u_extra_op_deg"]) - float(g[-1]["u_extra_bg_deg"])) / days
    v["drift_raan_op_deg_per_day"] = float(g[-1]["raan_change_op_deg"]) / days
    v["drift_raan_bg_deg_per_day"] = float(g[-1]["raan_change_bg_deg"]) / days
    shells = read("exp_c_shells_summary.csv")
    v["shell_zero_gap_km"] = min(float(r["gap_km"]) for r in shells if int(r["inter_pairs_total"]) == 0)
    v["shell_overlap_km"] = -float(shells[0]["min_radial_clearance_km"])
    ta = {r["rule"]: r for r in read("exp_d_time_aware.csv")}
    for c in ("30", "50", "69"):
        v[f"ta_{c}_own_km"] = float(ta[f"time_aware_{c}km"]["own_min_km"])
        v[f"ta_{c}_predicted_h"] = float(ta[f"time_aware_{c}km"]["screened_first_h"])
        v[f"ta_{c}_cascade_h"] = _first("first_conjunction_time_aware.csv", f"time_aware_{c}km")
    v["ta_greedy_cascade_h"] = _first("first_conjunction_time_aware.csv", "greedy_maximin")
    v["ta_greedy_predicted_screened_h"] = float(ta["greedy_maximin"]["screened_first_h"])
    v["ta_greedy_predicted_plain_h"] = float(ta["greedy_maximin"]["plain_first_h"])
    abl = read("ablate_greedy.csv")

    def pick(strategy: str, size: int, pool: str = "kronecker") -> list[dict[str, str]]:
        return [r for r in abl if r["strategy"] == strategy and int(r["pool_size"]) == size and r["pool"] == pool]

    v["g_speedup_1024"] = med(pick("resample", 1024), "seconds") / med(pick("incremental", 1024), "seconds")
    v["g_resample_1024_s"] = med(pick("resample", 1024), "seconds")
    v["g_incremental_1024_s"] = med(pick("incremental", 1024), "seconds")
    v["g_resample_1024_own_km"] = med(pick("resample", 1024), "own_min_km")
    v["g_incremental_2e18_own_km"] = med(pick("incremental", 262144), "own_min_km")
    v["g_incremental_2e18_s"] = med(pick("incremental", 262144), "seconds")
    v["g_uniform_2e18_own_km"] = med(pick("incremental", 262144, "uniform"), "own_min_km")
    b = _bench()
    for key, name in (("numpy", "numpy_f64"), ("f64", "jax_f64"), ("f32", "jax_f32")):
        v[f"bench_{key}_1e6_mpairs_s"] = b[(998991, name)] / 1e6
    bc = {r["what"]: float(r["median_s"]) for r in read("bench_cascade.csv")}
    v["bench_cascade_closed_f64_s"] = bc["closed_form_jax_f64"]
    v["bench_cascade_orbit_s"] = bc["cascade_one_orbit_with_conjunctions"]
    ho = {(r["scenario"], r["rule"]): r for r in read("exp_d_holdout.csv")}
    for sc, tag in (("inclination_45", "45"), ("sun_synchronous", "sso")):
        ta, gr = ho[(sc, "time_aware")], ho[(sc, "greedy_maximin")]
        v[f"ho_ta_{tag}_err_pct"] = 100 * float(ta["relative_error"])
        v[f"ho_greedy_{tag}_err_pct"] = 100 * float(gr["relative_error"])
        v[f"ho_{tag}_ta_cascade_h"] = float(ta["cascade_first_inter_h"])
        v[f"ho_{tag}_greedy_cascade_h"] = float(gr["cascade_first_inter_h"])
        v[f"ho_{tag}_ratio"] = float(ta["cascade_first_inter_h"]) / float(gr["cascade_first_inter_h"])
        v[f"ho_{tag}_ta_pred_h"] = float(ta["predicted_screened_first_h"])
        v[f"ho_greedy_{tag}_plain_h"] = float(gr["predicted_plain_first_h"])
    sv = {(r["inclination"], r["model"]): r for r in read("shortperiod_validation.csv")}
    v["sp_reduction_70"] = float(sv[("70 deg", "corrected")]["rms_reduction"])
    v["sp_reduction_53"] = float(sv[("53 deg", "corrected")]["rms_reduction"])
    v["shell_pairs_gap0"] = float(shells[0]["inter_pairs_total"])
    v["sp_uncorrected_rms_km"] = float(sv[("both", "uncorrected")]["rms_m"]) / 1e3
    v["sp_corrected_rms_km"] = float(sv[("both", "corrected")]["rms_m"]) / 1e3
    v["sp_rms_reduction"] = float(sv[("both", "corrected")]["rms_reduction"])
    v["sp_uncorrected_max_km"] = float(sv[("both", "uncorrected")]["max_m"]) / 1e3
    v["sp_corrected_max_km"] = float(sv[("both", "corrected")]["max_m"]) / 1e3
    pairs = read("shortperiod_pairs.csv")
    corr = [float(r["corrected_miss_m"]) for r in pairs]
    casc = [float(r["cascade_min_distance_m"]) for r in pairs]
    closed = [float(r["closed_form_miss_m"]) for r in pairs]
    v["sp_pairs_n"] = float(len(pairs))
    v["sp_pairs_corrected_median_error_m"] = statistics.median(abs(a - b) for a, b in zip(corr, casc, strict=True))
    v["sp_pairs_closed_median_error_km"] = (
        statistics.median(abs(a - b) for a, b in zip(closed, casc, strict=True)) / 1e3
    )
    shared = {r["rule"]: r for r in read("shortperiod_shared.csv")}
    v["sp_shared_closest_ratio"] = float(shared["random"]["closest_ratio"])
    v["sp_shared_random_ratio"] = float(shared["random"]["random_ratio"])
    md = {int(r["quantile_pct"]): float(r["relative_displacement_km"]) for r in read("margin_derived.csv")}
    v["margin_derived_p50_km"] = md[50]
    v["margin_derived_p90_km"], v["margin_derived_p95_km"] = md[90], md[95]
    wb = read("walker_background.csv")
    odd = [float(r["pairs_below_threshold"]) for r in wb if int(r["phasing"]) % 2 == 1]
    v["walker_odd_pairs"], v["walker_odd_pairs_max"] = min(odd), max(odd)
    v["walker_even_pairs_max"] = max(float(r["pairs_below_threshold"]) for r in wb if int(r["phasing"]) % 2 == 0)
    v["walker_f2_min_km"] = float(next(r for r in wb if int(r["phasing"]) == 2)["min_sep_km"])
    ws = read("walker_search.csv")
    v["walker_search_configs"] = float(len(ws))
    v["walker_search_min_cross_sats"] = min(float(r["cross_sats_below"]) for r in ws)
    num = read("numerics.csv")
    for form in ("asin", "acos"):
        v[f"num_{form}_f32_max_m"] = max(
            float(r["abs_error_m"]) for r in num if r["form"] == form and r["dtype"] == "float32"
        )
    for r in read("numerics_random.csv"):
        if r["dtype"] == "float32":
            v[f"num_random_{r['form']}_f32_max_m"] = float(r["max_abs_error_m"])
    e = {r["rule"]: r for r in read("exp_e_collision.csv")}
    v["e_inside_count"] = float(
        sum(
            float(r["cascade_inter_lo"])
            <= float(r["analytic_cross_expected_with_model_error"])
            <= float(r["cascade_inter_hi"])
            for r in e.values()
        )
    )
    v["e_rule_count"] = float(len(e))
    v["e_greedy_cross_lo"] = float(e["greedy_maximin"]["cascade_inter_lo"])
    v["e_greedy_cross_hi"] = float(e["greedy_maximin"]["cascade_inter_hi"])
    v2 = {r["rule"]: r for r in read("exp_e_collision_v2.csv")}
    v["e2_inside_cross"] = float(
        sum(
            float(r["cross_cascade_lo"]) <= float(r["cross_short_period_corrected"]) <= float(r["cross_cascade_hi"])
            for r in v2.values()
        )
    )
    v["e2_random_within_corrected"] = float(v2["random"]["within_short_period_corrected"])
    v["e2_random_within_lo"] = float(v2["random"]["within_cascade_lo"])
    v["e2_random_within_hi"] = float(v2["random"]["within_cascade_hi"])
    v["e2_halton_within_corrected"] = float(v2["halton"]["within_short_period_corrected"])
    v["e2_halton_within_lo"] = float(v2["halton"]["within_cascade_lo"])
    v["e2_halton_within_hi"] = float(v2["halton"]["within_cascade_hi"])
    v["e2_greedy_cross_corrected"] = float(v2["greedy_maximin"]["cross_short_period_corrected"])
    v["e2_ta_cross_corrected"] = float(v2["time_aware_50km"]["cross_short_period_corrected"])
    v["e2_ta_cross_lo"] = float(v2["time_aware_50km"]["cross_cascade_lo"])
    v["e2_ta_cross_hi"] = float(v2["time_aware_50km"]["cross_cascade_hi"])
    v["e_random_pairs_above_action"] = float(e["random"]["analytic_intra_pairs_above_action"])
    v["e_halton_pairs_above_action"] = float(e["halton"]["analytic_intra_pairs_above_action"])
    v["e_cross_phase_averaged"] = float(e["random"]["analytic_cross_expected_phase_averaged"])
    v["e_random_intra_closed"] = float(e["random"]["analytic_intra_expected"])
    v["e_random_intra_cascade"] = float(e["random"]["cascade_intra_expected"])
    v["e_greedy_cross_cascade"] = float(e["greedy_maximin"]["cascade_inter_expected"])
    v["e_greedy_cross_model_error"] = float(e["greedy_maximin"]["analytic_cross_expected_with_model_error"])
    return v


def tables() -> dict[str, str]:
    t: dict[str, str] = {}
    rows = []
    for rule in ORDER:
        r = _n1000(rule)
        bold = rule == "greedy_maximin"
        cells = [
            LABEL[rule],
            km(med(r, "own_min_km")),
            km(med(r, "cross_min_km")),
            f"{med(r, 'intra_below_5km'):.0f}",
            f"{med(r, 'inter_below_5km'):.0f}",
            fmt_time(_timing(rule)),
        ]
        rows.append([f"**{c}**" if bold else c for c in cells])
    t["exp_a"] = table(
        [
            "Rule",
            "Own min separation (km)",
            "Min separation to existing (km)",
            "Own pairs < 5 km",
            "Pairs to existing < 5 km",
            "Fill time (s)",
        ],
        rows,
    )

    rows = []
    for rule in ORDER:
        r = _b(rule)
        first = _first("first_conjunction.csv", rule)
        first_s = "< 1 min" if first < 1 / 60 else f"{first:.2f} h"
        rows.append(
            [
                LABEL[rule],
                f"{max(int(x['intra_pairs']) for x in r)}",
                f"{statistics.mean(int(x['intra_pairs']) for x in r):.0f}",
                f"{statistics.mean(int(x['inter_pairs']) for x in r[1:]):.0f}",
                first_s,
            ]
        )
    t["exp_b"] = table(
        [
            "Rule",
            "Intra pairs < 5 km per day, maximum",
            "Intra, mean",
            "Cross pairs < 5 km per day, mean (days 2–30)",
            "First cross conjunction (cascade)",
        ],
        rows,
    )

    rows = []
    for r in read("exp_c_shells_summary.csv"):
        first = r["first_inter_h"]
        first_s = (
            "none"
            if first == "nan"
            else (f"{float(first):.2f} h" if float(first) < 24 else f"{float(first) / 24:.1f} days")
        )
        rows.append(
            [
                f"{float(r['gap_km']):g} km",
                f"{float(r['min_radial_clearance_km']):.1f} km",
                f"{float(r['min_inter_km']):.2f} km",
                f"{int(r['inter_pairs_total']):,}",
                first_s,
                ci(
                    float(r["expected_collisions_inter"]),
                    float(r["expected_collisions_inter_lo"]),
                    float(r["expected_collisions_inter_hi"]),
                ),
            ]
        )
    t["exp_c"] = table(
        [
            "Gap",
            "Smallest radial clearance",
            "Closest cross approach",
            "Cross pairs < 5 km in 30 days",
            "First conjunction",
            "Expected collisions, σ = 100 m (95% interval)",
        ],
        rows,
    )

    rows = [
        [
            f"{float(r['margin_km']):g} km",
            f"{float(r['predicted_first_h']):.1f} h",
            f"{float(r['cascade_first_inter_h']):.2f} h",
        ]
        for r in read("calibrate_margin.csv")
    ]
    t["exp_d_calibration"] = table(
        ["Screening margin", "Predicted first conjunction", "Cascade first conjunction"], rows
    )

    ta = {r["rule"]: r for r in read("exp_d_time_aware.csv")}
    rows = []
    for rule, label in (
        ("greedy_maximin", "Greedy maximin"),
        ("time_aware_30km", "Time-aware, 30 km clearance"),
        ("time_aware_50km", "Time-aware, 50 km clearance"),
        ("time_aware_69km", "Time-aware, 69 km clearance"),
    ):
        rows.append(
            [
                label,
                f"{float(ta[rule]['own_min_km']):.1f}",
                f"{float(ta[rule]['screened_first_h']):.1f} h",
                f"{_first('first_conjunction_time_aware.csv', rule):.2f} h",
            ]
        )
    t["exp_d"] = table(
        [
            "Rule",
            "Own min separation (km)",
            "Predicted first conjunction (25 km screen)",
            "Cascade first conjunction (5 km)",
        ],
        rows,
    )

    rows = []
    for r in read("exp_e_collision_v2.csv"):
        f = {k: float(v) for k, v in r.items() if k != "rule"}
        v1 = next(x for x in read("exp_e_collision.csv") if x["rule"] == r["rule"])
        rows.append(
            [
                B_LABEL[r["rule"]],
                f"{f['within_sigma_only']:.3g}",
                f"{f['within_short_period_corrected']:.3g}",
                ci(f["within_cascade"], f["within_cascade_lo"], f["within_cascade_hi"]),
                f"{f['cross_sigma_only']:.3g}",
                f"{f['cross_short_period_corrected']:.3g}",
                f"{float(v1['analytic_cross_expected_with_model_error']):.3g}",
                ci(f["cross_cascade"], f["cross_cascade_lo"], f["cross_cascade_hi"]),
            ]
        )
    t["exp_e"] = table(
        [
            "Rule",
            "Within: closed form",
            "Within: corrected",
            "Within: cascade (95% interval)",
            "Against existing: closed form",
            "Against existing: corrected",
            "Against existing: fitted model error (comparison)",
            "Against existing: cascade (95% interval)",
        ],
        rows,
    )

    rows = []
    for r in read("exp_e_sigma_v2.csv"):
        f = {k: float(v) for k, v in r.items() if k != "rule"}
        for kind, label in (("cross", "Against existing"), ("within", "Within")):
            if f[f"{kind}_cascade_hi"] == 0 and f[f"{kind}_short_period_corrected"] == 0:
                continue
            est = f[f"{kind}_short_period_corrected"]
            inside = f[f"{kind}_cascade_lo"] <= est <= f[f"{kind}_cascade_hi"]
            rows.append(
                [
                    B_LABEL[r["rule"]],
                    label,
                    f"{f['sigma_m']:g}",
                    f"{est:.3g}",
                    ci(f[f"{kind}_cascade"], f[f"{kind}_cascade_lo"], f[f"{kind}_cascade_hi"]),
                    "yes" if inside else "no",
                ]
            )
    t["exp_e_sigma"] = table(
        ["Rule", "Pairs", "σ (m)", "Corrected (30 days)", "Cascade (95% interval)", "Corrected inside interval"], rows
    )

    rows = []
    for r in read("shortperiod_validation.csv"):
        rows.append(
            [
                r["inclination"].replace(" deg", "°"),
                r["model"],
                f"{float(r['rms_m']) / 1e3:.2f}",
                f"{float(r['p95_m']) / 1e3:.2f}",
                f"{float(r['max_m']) / 1e3:.2f}",
                f"{float(r['rms_reduction']):.1f}×" if r["model"] == "corrected" else "",
            ]
        )
    t["shortperiod"] = table(
        ["Inclination", "Model", "RMS error (km)", "95th percentile (km)", "Maximum (km)", "RMS reduction"], rows
    )

    rows = []
    for r in read("exp_d_holdout.csv"):
        f = {k: float(v) for k, v in r.items() if k not in ("scenario", "rule")}
        rows.append(
            [
                f"{f['background_deg']:g}° / {f['operator_deg']:g}°",
                B_LABEL.get(r["rule"], "Time-aware, 50 km clearance"),
                f"{f['own_min_km']:.1f}",
                f"{f['predicted_screened_first_h']:.2f} h",
                f"{f['predicted_plain_first_h']:.2f} h",
                f"{f['cascade_first_inter_h']:.2f} h",
                f"{100 * f['relative_error']:+.0f}%",
            ]
        )
    t["exp_d_holdout"] = table(
        [
            "Background / operator",
            "Rule",
            "Own min separation (km)",
            "Predicted (25 km screen)",
            "Predicted (5 km)",
            "Cascade first conjunction",
            "Screened prediction against cascade",
        ],
        rows,
    )

    b = _bench()
    rows = []
    for pairs, label in ((9870, "10⁴"), (99681, "10⁵"), (998991, "10⁶")):
        rows.append(
            [
                label,
                f"{b[(pairs, 'numpy_f64')] / 1e6:.1f} M/s",
                f"{b[(pairs, 'jax_f64')] / 1e6:.1f} M/s",
                f"{b[(pairs, 'jax_f32')] / 1e6:.1f} M/s",
                f"{_compile_range(pairs)} s",
            ]
        )
    t["bench"] = table(["Pairs", "NumPy f64", "JAX f64", "JAX f32", "JAX compile"], rows)
    return t


def main() -> None:
    out = RESULTS / "tables"
    out.mkdir(exist_ok=True)
    text = README.read_text()
    for name, md in tables().items():
        (out / f"{name}.md").write_text(md)
        pattern = re.compile(rf"(<!-- BEGIN table:{name} -->\n).*?(<!-- END table:{name} -->)", re.S)
        text = pattern.sub(lambda m, block=md: m.group(1) + block + m.group(2), text)
    README.write_text(text)


if __name__ == "__main__":
    main()
