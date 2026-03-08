"""Difficulty (1-100) to concrete parameter mapping."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class DifficultyParams:
    """Concrete generation parameters derived from a difficulty level."""

    given_pct: float
    cage_size_max: int
    cross_box_allowed: bool


def compute_params(difficulty: int) -> DifficultyParams:
    """Map difficulty in [1, 100] to concrete generation parameters.

    given_pct:        0.40 at d=1  ->  0.0 at d=100
    cage_size_max:    3 at d=1     ->  6 at d=100
    cross_box_allowed: False for d<40, True for d>=40
    """
    t = (difficulty - 1) / 99.0  # 0.0 at d=1, 1.0 at d=100
    given_pct = 0.40 * (1.0 - t)
    cage_size_max = min(6, 3 + math.floor(3 * t))
    cross_box_allowed = difficulty >= 40
    return DifficultyParams(
        given_pct=given_pct,
        cage_size_max=cage_size_max,
        cross_box_allowed=cross_box_allowed,
    )
