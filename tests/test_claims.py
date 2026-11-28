"""The README quotes numbers; this test checks each one against the data it came from.

Two kinds of check, using only the committed CSVs (no cascade):

1. every results table of the README equals the one `experiments/make_tables.py` builds;
2. every number quoted in prose equals `make_tables.values()[key]` at the precision quoted.

The mapping from claim to CSV-derived value is the CLAIMS list below: (key, format, text), where
`text` is the README sentence fragment with `{v}` where the number stands. A number edited by hand
no longer matches its fragment and the test fails. Negative numbers are written with a leading
Unicode minus in the README and in `text`; the value is formatted as its absolute value.
"""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import make_tables  # noqa: E402

README = (ROOT / "README.md").read_text()

CLAIMS: list[tuple[str, str, str]] = [
    # Key results
    ("a_greedy_maximin_own_km", ".1f", "minimum separation of {v} km from each other"),
    ("a_greedy_maximin_cross_km", ".1f", "and {v} km from the 500-satellite background"),
    ("first_greedy_h", ".2f", "that clearance lasts {v} h in cascade"),
    ("drift_u_deg_per_day", ".2f", "apart in phase at −{v} °/day"),
    ("shell_zero_gap_km", ".0f", "A radial gap of {v} km between the shells"),
    ("ta_50_cascade_h", ".2f", "delays the first one to {v} h in cascade, against"),
    ("ta_greedy_cascade_h", ".2f", "against {v} h for greedy"),
    ("bench_f32_1e6_mpairs_s", ".1f", "screens {v} million pairs per second"),
    # Experiment A
    ("walker_search_configs", ",.0f", "none of the {v} Walker configurations"),
    ("walker_search_min_cross_sats", ".0f", "leaves fewer than {v} of its satellites"),
    ("walker_odd_pairs", ".0f", "every odd F puts at least {v} pairs"),
    ("walker_odd_pairs_max", ".0f", "(750 for F = 19)".replace("750", "{v}")),
    ("num_acos_f32_max_m", ".0f", "with a worst error of {v} m in the tested geometries"),
    ("num_asin_f32_max_m", ".2f", "the half-angle form errs by up to {v} m"),
    ("num_random_asin_f32_max_m", ".1f", "worst float32 errors are {v} m and"),
    ("num_random_acos_f32_max_m", ".0f", "m and {v} m (`results/numerics_random.csv`)"),
    # Experiment B
    ("drift_u_deg_per_day", ".3f", "drifts at −{v} °/day in cascade"),
    ("drift_raan_op_deg_per_day", ".3f", "the node drifts at −{v} °/day at 70°"),
    ("drift_raan_bg_deg_per_day", ".3f", "and −{v} °/day at 53°"),
    ("first_greedy_h", ".2f", "first conjunction is at {v} h in cascade and"),
    ("first_greedy_analytic_h", ".2f", "cascade and {v} h in the analytic re-screen"),
    # Experiment C
    ("shell_overlap_km", ".1f", "they overlap radially by {v} km"),
    ("shell_zero_gap_km", ".0f", "no conjunction in 30 days is {v} km."),
    # Experiment D
    ("ta_greedy_cascade_h", ".2f", "from {v} h to"),
    ("ta_50_cascade_h", ".2f", "h to {v} h; at greedy's own"),
    ("ta_69_cascade_h", ".2f", "it delays it to {v} h."),
    ("ta_greedy_predicted_screened_h", ".1f", "{v} h at the 25 km screen"),
    ("ta_greedy_predicted_plain_h", ".1f", "and {v} h at 5 km, against"),
    ("ta_greedy_cascade_h", ".2f", "against {v} h in cascade."),
    # Experiment E
    ("e_random_pairs_above_action", ".0f", "for random placement {v} pairs exceed"),
    ("e_halton_pairs_above_action", ".0f", "for Halton {v}, for the rest none"),
    ("e_cross_phase_averaged", ".2f", "the phase average agree ({v})"),
    ("e_random_intra_closed", ".1f", "({v} against"),
    ("e_random_intra_cascade", ".1f", "against {v} for random placement"),
    ("ho_ta_45_err_pct", ".0f", "earlier than cascade by {v}% in the 45° scenario"),
    ("ho_ta_sso_err_pct", ".0f", "by {v}% in the sun-synchronous one"),
    ("ho_45_ratio", ".1f", "delays the first cross-operator conjunction by {v}× in the 45° scenario"),
    ("ho_45_ta_cascade_h", ".2f", "({v} h against"),
    ("ho_45_greedy_cascade_h", ".2f", "h against {v} h for greedy)"),
    ("ho_sso_ratio", ".1f", "and by {v}× in the sun-synchronous one"),
    ("ho_sso_ta_cascade_h", ".2f", "({v} h against"),
    ("ho_sso_greedy_cascade_h", ".2f", "h against {v} h for greedy)"),
    ("ho_greedy_45_plain_h", ".2f", "({v} h and"),
    ("ho_greedy_sso_plain_h", ".2f", "h and {v} h against"),
    ("e_inside_count", ".0f", "inside the cascade interval for {v} of the"),
    ("sp_uncorrected_rms_km", ".2f", "from {v} km to"),
    ("sp_corrected_rms_km", ".2f", "km to {v} km (19.9×)"),
    ("sp_rms_reduction", ".1f", "({v}×) and the maximum"),
    ("sp_uncorrected_max_km", ".2f", "the maximum from {v} km to"),
    ("sp_corrected_max_km", ".2f", "km to {v} km. The remaining"),
    ("sp_pairs_corrected_median_error_m", ".0f", "is {v} m, against"),
    ("sp_pairs_closed_median_error_km", ".2f", "m, against {v} km for the closed form"),
    ("sp_shared_closest_ratio", ".2f", "closest pairs is {v} times"),
    ("sp_shared_random_ratio", ".2f", "against {v} for random pairs"),
    ("margin_derived_p90_km", ".1f", "relative length of {v} km at its 90th"),
    ("margin_derived_p95_km", ".1f", "percentile and {v} km at its 95th"),
    ("e2_inside_cross", ".0f", "inside the cascade interval for {v} of the 6"),
    ("e_greedy_cross_lo", ".3f", "interval {v}–"),
    ("e_greedy_cross_hi", ".3f", "–{v}). The exception"),
    ("e2_greedy_cross_corrected", ".3f", "({v} for greedy"),
    ("e2_ta_cross_corrected", ".3f", "time-aware, {v} against"),
    ("e2_ta_cross_lo", ".3f", "against {v}–"),
    ("e2_random_within_corrected", ".2f", "for random placement, {v}, lies"),
    ("e2_random_within_lo", ".2f", "interval {v}–"),
    ("e2_halton_within_corrected", ".3f", "for Halton it is {v} against"),
    # Greedy design and benchmark
    ("g_speedup_1024", ".0f", "which is {v}× faster at equal pool size"),
    ("g_incremental_1024_s", ".2f", "(K = 1,024: {v} s against"),
    ("g_resample_1024_s", ".0f", "against {v} s) and lets the pool grow"),
    ("g_incremental_2e18_own_km", ".1f", "That reaches {v} km in"),
    ("g_incremental_2e18_s", ".1f", "km in {v} s, against"),
    ("g_resample_1024_own_km", ".1f", "against {v} km in"),
    ("g_resample_1024_s", ".0f", "km in {v} s for the resampling design"),
    ("g_incremental_2e18_own_km", ".1f", "equal size ({v} against"),
    ("g_uniform_2e18_own_km", ".1f", "against {v} km). A test"),
    ("bench_cascade_closed_f64_s", ".3f", "takes {v} s in JAX float64"),
    ("bench_cascade_orbit_s", ".3f", "conjunction detection in {v} s"),
]


@pytest.fixture(scope="module")
def values() -> dict[str, float]:
    return make_tables.values()


@pytest.mark.parametrize(("key", "fmt", "text"), CLAIMS, ids=[f"{k}:{t[:40]}" for k, _, t in CLAIMS])
def test_prose_number_matches_data(values: dict[str, float], key: str, fmt: str, text: str) -> None:
    expected = text.format(v=format(abs(values[key]), fmt))
    assert expected in README, f"README does not contain {expected!r}; data says {key} = {values[key]!r}"


@pytest.mark.parametrize("name", sorted(make_tables.tables()))
def test_readme_table_matches_data(name: str) -> None:
    match = re.search(rf"<!-- BEGIN table:{name} -->\n(.*?)<!-- END table:{name} -->", README, re.S)
    assert match, f"README has no block for table {name}"
    assert match.group(1) == make_tables.tables()[name]


def test_every_table_block_is_generated() -> None:
    blocks = set(re.findall(r"<!-- BEGIN table:(\w+) -->", README))
    assert blocks == set(make_tables.tables())


def test_no_test_count_is_quoted() -> None:
    """Quoted test counts go stale; the README says what is checked, not how many tests there are."""
    assert not re.search(r"\b\d+ tests\b", README)


NOTE = (ROOT / "notes" / "technical_note.tex").read_text()

# The same audit for the technical note: (key, format, LaTeX fragment with {v}).
NOTE_CLAIMS: list[tuple[str, str, str]] = [
    ("g_speedup_1024", ".0f", "${v}\\times$ faster at equal"),
    ("g_incremental_1024_s", ".2f", "({v}\\,s against"),
    ("g_resample_1024_s", ".0f", "\\,s against {v}\\,s on an Apple"),
    ("g_incremental_2e18_s", ".1f", "km in {v}\\,s, against"),
    ("bench_f32_1e6_mpairs_s", ".1f", "and {v} million in JAX float32"),
    ("bench_cascade_closed_f64_s", ".3f", "take {v}\\,s in JAX float64"),
    ("bench_cascade_orbit_s", ".3f", "detection takes {v}\\,s"),
    ("shell_pairs_gap0", ",.0f", "{v} at gap 0"),
    ("shell_overlap_km", ".1f", "gap minus {v}\\,km"),
    ("shell_zero_gap_km", ".0f", "and none at {v}, 25 or 30\\,km"),
    ("ta_30_cascade_h", ".2f", "5.4 and {v}, 5.4 and"),
    ("ta_50_cascade_h", ".2f", "5.4 and {v}, and 3.9"),
    ("ta_69_cascade_h", ".2f", "3.9 and {v}\\,h, against greedy's"),
    ("ta_greedy_cascade_h", ".2f", "against greedy's {v}\\,h. The 50"),
    ("ho_ta_45_err_pct", ".0f", "earlier than cascade by {v}\\% and"),
    ("ho_ta_sso_err_pct", ".0f", "by 17\\% and {v}\\%:"),
    ("ho_45_ta_pred_h", ".2f", "{v} against 6.03"),
    ("ho_45_ta_cascade_h", ".2f", "against {v}\\,h and"),
    ("ho_sso_ta_pred_h", ".2f", "and {v} against 4.55"),
    ("ho_sso_ta_cascade_h", ".2f", "against {v}\\,h, for greedy"),
    ("ho_45_greedy_cascade_h", ".2f", "first conjunctions of {v} and"),
    ("ho_sso_greedy_cascade_h", ".2f", "and {v}\\,h. The margin"),
    ("ho_45_ratio", ".1f", "greedy is {v} and"),
    ("ho_sso_ratio", ".1f", "greedy is 4.7 and {v} times"),
    ("margin_derived_p50_km", ".1f", "relative length of {v}\\,km at the median"),
    ("margin_derived_p90_km", ".1f", "median, {v}\\,km at the 90th"),
    ("margin_derived_p95_km", ".1f", "percentile and {v}\\,km at the 95th"),
    ("sp_uncorrected_rms_km", ".2f", "mean-element model, {v}\\,km (maximum"),
    ("sp_uncorrected_max_km", ".2f", "(maximum {v}\\,km), falls"),
    ("sp_corrected_rms_km", ".2f", "falls to {v}\\,km (maximum"),
    ("sp_corrected_max_km", ".2f", "(maximum {v}\\,km) with the correction"),
    ("sp_rms_reduction", ".1f", "a reduction of {v} ("),
    ("sp_reduction_70", ".1f", "({v} at $70^\\circ$"),
    ("sp_reduction_53", ".1f", "{v} at $53^\\circ$"),
    ("sp_pairs_corrected_median_error_m", ".0f", "is {v}\\,m against"),
    ("sp_pairs_closed_median_error_km", ".2f", "\\,m against {v}\\,km for the closed form"),
    ("sp_shared_closest_ratio", ".2f", "has an rms of {v} times"),
    ("sp_shared_random_ratio", ".2f", "against {v} for random pairs"),
    ("e2_random_within_corrected", ".2f", "Random & 11.4 & {v} &"),
    ("e2_halton_within_corrected", ".3f", "Halton & 6.49 & {v} &"),
    ("e2_inside_cross", ".0f", "interval for {v} of the 6 placements"),
    ("e2_ta_cross_lo", ".3f", "time-aware 0.066 against {v}--"),
]


@pytest.mark.parametrize(("key", "fmt", "text"), NOTE_CLAIMS, ids=[f"{k}:{t[:36]}" for k, _, t in NOTE_CLAIMS])
def test_note_number_matches_data(values: dict[str, float], key: str, fmt: str, text: str) -> None:
    expected = text.format(v=format(abs(values[key]), fmt))
    assert expected in NOTE, f"the note does not contain {expected!r}; data says {key} = {values[key]!r}"
