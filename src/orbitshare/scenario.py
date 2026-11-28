"""Load the experiment scenario from configs/scenario.toml."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

from orbitshare.constants import R_EARTH

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "scenario.toml"


@dataclass(frozen=True)
class Background:
    """The existing operator: a Walker constellation (inclination in rad)."""

    inclination: float  # rad
    total: int
    planes: int
    phasing: int


@dataclass(frozen=True)
class Operator:
    """The operator being deployed (inclination in rad)."""

    inclination: float  # rad
    n_max: int
    record_every: int


@dataclass(frozen=True)
class Collision:
    """Assumed uncertainty and hard-body radius for collision probabilities, in metres."""

    hbr: float  # m, combined hard-body radius
    sigma: float  # m, combined 1-sigma position uncertainty, isotropic (assumed)
    pc_action: float  # per-encounter probability above which action is normally taken
    model_sigma: float  # m, error of the mean-element closed form relative to cascade, calibrated


@dataclass(frozen=True)
class Shells:
    """Experiment C: radial gaps (m) and duration (days)."""

    gaps: tuple[float, ...]  # m, operator shell above the background shell
    days: float


@dataclass(frozen=True)
class Holdout:
    """A held-out scenario: same shell and threshold, other inclinations (rad)."""

    name: str
    background_inclination: float
    operator_inclination: float


@dataclass(frozen=True)
class TimeAware:
    """Experiment D: horizon (s), screening margin (m), own clearances (m) and calibration margins (m)."""

    horizon: float  # s
    screening_margin: float  # m added to the threshold when predicting conjunctions (J2 short-period terms)
    own_clearances: tuple[float, ...]  # m of closest approach within the operator's own constellation
    calibration_margins: tuple[float, ...]  # m, margins compared in experiments/calibrate_margin.py
    holdouts: tuple[Holdout, ...]  # scenarios on which the fixed margin is tested, not calibrated


@dataclass(frozen=True)
class Scenario:
    """One experiment scenario: shell radius (m), threshold (m) and the sections above, in SI units."""

    radius: float  # m, orbit radius of the shell
    threshold: float  # m
    background: Background
    operator: Operator
    rule_names: tuple[str, ...]
    pool_size: int
    seeds: tuple[int, ...]
    walker_planes: int
    walker_phasing: int
    exp_b_days: float
    exp_b_drag: bool
    collisional_timestep: float  # s
    collision: Collision
    shells: Shells
    time_aware: TimeAware

    def chord_angle(self, distance: float) -> float:
        """Geocentric angle (rad) of a straight-line `distance` (m) on this shell."""
        return 2.0 * math.asin(distance / (2.0 * self.radius))

    @property
    def threshold_angle(self) -> float:
        """Threshold expressed as a geocentric angle (rad) on this shell.

        The threshold is a straight-line distance, as in cascade, so it maps to the
        chord angle 2 asin(d / 2R), the inverse of `separation.miss_distance`.
        """
        return self.chord_angle(self.threshold)


def load(path: Path = DEFAULT_CONFIG) -> Scenario:
    """Read a scenario TOML file. Angles are converted to radians and lengths to metres."""
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    bg, op = cfg["background"], cfg["operator"]
    return Scenario(
        radius=R_EARTH + 1e3 * cfg["shell"]["altitude_km"],
        threshold=1e3 * cfg["shell"]["threshold_km"],
        background=Background(
            inclination=math.radians(bg["inclination_deg"]),
            total=bg["total"],
            planes=bg["planes"],
            phasing=bg["phasing"],
        ),
        operator=Operator(
            inclination=math.radians(op["inclination_deg"]),
            n_max=op["n_max"],
            record_every=op["record_every"],
        ),
        rule_names=tuple(cfg["rules"]["names"]),
        pool_size=cfg["rules"]["pool_size"],
        seeds=tuple(cfg["rules"]["seeds"]),
        walker_planes=cfg["walker_operator"]["planes"],
        walker_phasing=cfg["walker_operator"]["phasing"],
        exp_b_days=cfg["exp_b"]["days"],
        exp_b_drag=cfg["exp_b"]["drag"],
        collisional_timestep=cfg["exp_b"]["collisional_timestep_s"],
        collision=Collision(
            hbr=cfg["collision"]["hbr_m"],
            sigma=cfg["collision"]["sigma_m"],
            pc_action=cfg["collision"]["pc_action"],
            model_sigma=cfg["collision"]["model_sigma_m"],
        ),
        shells=Shells(gaps=tuple(1e3 * g for g in cfg["shells"]["gaps_km"]), days=cfg["shells"]["days"]),
        time_aware=TimeAware(
            horizon=86400.0 * cfg["time_aware"]["horizon_days"],
            screening_margin=1e3 * cfg["time_aware"]["screening_margin_km"],
            own_clearances=tuple(1e3 * c for c in cfg["time_aware"]["own_clearance_km"]),
            calibration_margins=tuple(1e3 * m for m in cfg["time_aware"]["calibration_margins_km"]),
            holdouts=tuple(
                Holdout(
                    name=name,
                    background_inclination=math.radians(h["background_inclination_deg"]),
                    operator_inclination=math.radians(h["operator_inclination_deg"]),
                )
                for name, h in cfg["time_aware"].get("holdout", {}).items()
            ),
        ),
    )
