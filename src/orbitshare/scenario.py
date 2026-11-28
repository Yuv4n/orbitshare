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
    inclination: float  # rad
    total: int
    planes: int
    phasing: int


@dataclass(frozen=True)
class Operator:
    inclination: float  # rad
    n_max: int
    record_every: int


@dataclass(frozen=True)
class Scenario:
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

    @property
    def threshold_angle(self) -> float:
        """Threshold expressed as a geocentric angle (rad) on this shell.

        The threshold is a straight-line distance, as in cascade, so it maps to the
        chord angle 2 asin(d / 2R), the inverse of `separation.miss_distance`.
        """
        return 2.0 * math.asin(self.threshold / (2.0 * self.radius))


def load(path: Path = DEFAULT_CONFIG) -> Scenario:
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
    )
