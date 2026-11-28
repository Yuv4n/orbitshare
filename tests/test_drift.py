import math

import pytest

from orbitshare.constants import R_EARTH, SECONDS_PER_DAY
from orbitshare.drift import nodal_rate

SIDEREAL_YEAR_DAYS = 365.2564


def test_sun_synchronous_check() -> None:
    """A ~800 km orbit at ~98.6 deg regresses ~360 deg per year eastward."""
    rate = nodal_rate(R_EARTH + 800e3, math.radians(98.6))
    deg_per_day = math.degrees(rate) * SECONDS_PER_DAY
    assert deg_per_day == pytest.approx(360.0 / SIDEREAL_YEAR_DAYS, rel=0.02)


def test_prograde_regresses_westward() -> None:
    assert nodal_rate(R_EARTH + 550e3, math.radians(53.0)) < 0


def test_polar_has_no_regression() -> None:
    assert nodal_rate(R_EARTH + 550e3, math.pi / 2) == pytest.approx(0.0, abs=1e-15)


def test_scenario_relative_drift() -> None:
    """The numbers quoted in the note: 70 deg against 53 deg at 550 km."""
    from orbitshare.drift import relative_drift

    d_raan, d_u = relative_drift(R_EARTH + 550e3, math.radians(70.0), math.radians(53.0))
    per_day = 180.0 / math.pi * SECONDS_PER_DAY
    assert d_raan * per_day == pytest.approx(1.94, abs=0.01)
    assert d_u * per_day == pytest.approx(-7.32, abs=0.01)
