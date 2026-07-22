"""The boundary between the AI Farm and "the rest of the platform".

Per the spec, the farm contains no Risk/Data/Execution/Audit Agents and no
live trading access -- those roles already exist elsewhere. This module is a
deliberately thin, one-way, append-only stand-in for that boundary:
ManagerAgent may ``submit`` an idea that has cleared the survival bar and a
higher platform-submission threshold; nothing in this repo ever executes it.

It also holds two small pieces of reference data the Evaluator needs:
- BASELINE_PLATFORM_LIBRARY: a stand-in for strategies the platform already
  runs, used only for novelty scoring.
- baseline_book_returns: a stand-in for the existing platform book's return
  stream, used only for the portfolio-contribution score (correlation).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

from .evaluation.scorer import ScoreCard
from .models import Idea
from .permissions import manager_only

BASELINE_PLATFORM_LIBRARY: List[dict] = [
    {
        "template": "momentum",
        "category": "long_or_short_opportunity",
        "market": "equity_index",
        "horizon": "daily",
        "params": {"lookback": 50, "threshold": 0.01},
    },
    {
        "template": "mean_reversion",
        "category": "better_entry_or_exit_rule",
        "market": "fx_major",
        "horizon": "daily",
        "params": {"lookback": 20, "z_entry": 1.5},
    },
    {
        "template": "vol_target_allocation",
        "category": "portfolio_allocation_improvement",
        "market": "equity_index",
        "horizon": "daily",
        "params": {"mom_lookback": 30, "vol_lookback": 30, "target_vol": 0.15},
    },
]

_HORIZON_PERIODS_PER_YEAR = {"intraday": 252 * 26, "daily": 252, "weekly": 52}


def baseline_book_returns(horizon: str, n: int, seed: int = 4242) -> pd.Series:
    payload = f"platform_book|{horizon}|{n}|{seed}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    local_seed = int.from_bytes(digest[:4], "big") % (2**31 - 1)
    rng = np.random.default_rng(local_seed)
    periods_per_year = _HORIZON_PERIODS_PER_YEAR.get(horizon, 252)
    dt = 1.0 / periods_per_year
    mu, sigma = 0.08, 0.14
    returns = rng.normal(mu * dt, sigma * np.sqrt(dt), size=n)
    return pd.Series(returns)


@dataclass(frozen=True)
class PlatformSubmission:
    idea: Idea
    scorecard: ScoreCard
    generation: int


class PlatformHandoff:
    """One-way, append-only. Only ManagerAgent may call ``submit``."""

    def __init__(self):
        self._submissions: List[PlatformSubmission] = []

    @manager_only
    def submit(self, idea: Idea, scorecard: ScoreCard, generation: int) -> None:
        self._submissions.append(PlatformSubmission(idea, scorecard, generation))

    def log(self) -> List[PlatformSubmission]:
        return list(self._submissions)
