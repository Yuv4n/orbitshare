import math

import pytest

from slotscreen.constants import R_EARTH, SECONDS_PER_DAY
from slotscreen.drift import nodal_rate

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
