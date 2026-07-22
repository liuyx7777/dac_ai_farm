"""Deterministic, vectorized backtest engine.

Positions are shifted by one bar before being applied to returns so a
strategy can never trade on information from the bar it's sizing (no
lookahead). This engine is invoked only by evaluation.scorer.Evaluator, which
is itself only ever called by ManagerAgent -- Money-Making Agents never run
their own backtests or see raw results before the Manager records them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .costs import CostModel


@dataclass
class BacktestResult:
    returns_gross: pd.Series
    returns_net: pd.Series
    equity_curve: pd.Series
    turnover: float
    positions: pd.Series


def run_backtest(prices: pd.Series, positions: pd.Series, cost_model: CostModel) -> BacktestResult:
    positions = positions.reindex(prices.index).fillna(0.0)
    price_returns = prices.pct_change().fillna(0.0)

    traded_positions = positions.shift(1).fillna(0.0)
    returns_gross = traded_positions * price_returns

    costs = cost_model.cost_series(positions)
    returns_net = returns_gross - costs

    equity_curve = (1.0 + returns_net).cumprod()

    return BacktestResult(
        returns_gross=returns_gross,
        returns_net=returns_net,
        equity_curve=equity_curve,
        turnover=float(positions.diff().abs().fillna(positions.abs()).sum()),
        positions=positions,
    )
