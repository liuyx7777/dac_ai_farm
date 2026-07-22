"""The survival bar. This is deliberately the single most access-controlled
object in the farm: agents must never be able to change it (spec). Only
``SurvivalBar.update`` (manager-only) may move it, and it only ever moves
up -- the floor is monotonically non-decreasing, and it periodically
"stress tests" the population with a temporarily higher bar, matching the
spec's "periodically raise or reset the survival bar" requirement.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from ..permissions import Role, manager_only


@dataclass(frozen=True)
class SurvivalBarState:
    generation: int
    floor: float
    percentile: float
    effective_threshold: float
    is_stress_generation: bool


class SurvivalBar:
    def __init__(
        self,
        initial_floor: float = 0.35,
        percentile: float = 40.0,
        ratchet_every: int = 3,
        ratchet_amount: float = 0.03,
        stress_every: int = 5,
        stress_bonus: float = 0.12,
    ):
        self._floor = initial_floor
        self._percentile = percentile
        self._ratchet_every = ratchet_every
        self._ratchet_amount = ratchet_amount
        self._stress_every = stress_every
        self._stress_bonus = stress_bonus
        self._history: List[SurvivalBarState] = []

    @property
    def current(self) -> SurvivalBarState:
        if not self._history:
            raise RuntimeError("SurvivalBar.update must be called at least once before use")
        return self._history[-1]

    @manager_only
    def update(self, generation_scores: List[float], generation: int) -> SurvivalBarState:
        # Monotonic ratchet: every N generations, raise the floor -- and never lower it,
        # even if the farm has a weak generation.
        if generation > 0 and generation % self._ratchet_every == 0:
            self._floor += self._ratchet_amount

        # The bar may also rise organically if the population is genuinely improving:
        # a floor pegged to the median of *this* generation's scores, but only upward.
        if generation_scores:
            median_score = float(np.median(generation_scores))
            self._floor = max(self._floor, min(median_score, 0.9))

        is_stress = self._stress_every > 0 and generation > 0 and generation % self._stress_every == 0
        percentile = self._percentile + (self._stress_bonus * 100 if is_stress else 0.0)
        percentile = min(percentile, 95.0)

        percentile_threshold = float(np.percentile(generation_scores, percentile)) if generation_scores else self._floor
        effective_threshold = max(self._floor, percentile_threshold)
        if is_stress:
            effective_threshold += self._stress_bonus

        state = SurvivalBarState(
            generation=generation,
            floor=self._floor,
            percentile=percentile,
            effective_threshold=effective_threshold,
            is_stress_generation=is_stress,
        )
        self._history.append(state)
        return state

    def is_survivor(self, score: float) -> bool:
        return score >= self.current.effective_threshold
