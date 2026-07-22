from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Metrics:
    net_profit_pct: float
    cagr: float
    annual_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    win_rate: float
    profit_factor: float
    turnover: float


def compute_metrics(returns_net: pd.Series, equity_curve: pd.Series, turnover: float, periods_per_year: int) -> Metrics:
    n = len(returns_net)
    if n == 0 or equity_curve.empty:
        return Metrics(0, 0, 0, 0, 0, 0, 0, 0, 0, turnover)

    net_profit_pct = float(equity_curve.iloc[-1] - 1.0)
    years = max(n / periods_per_year, 1e-9)
    final_equity = max(float(equity_curve.iloc[-1]), 1e-9)
    cagr = final_equity ** (1.0 / years) - 1.0

    vol = float(returns_net.std(ddof=0)) * np.sqrt(periods_per_year)
    mean = float(returns_net.mean()) * periods_per_year
    sharpe = mean / vol if vol > 1e-12 else 0.0

    downside = returns_net[returns_net < 0]
    downside_vol = float(downside.std(ddof=0)) * np.sqrt(periods_per_year) if len(downside) > 1 else 0.0
    sortino = mean / downside_vol if downside_vol > 1e-12 else 0.0

    running_max = equity_curve.cummax()
    drawdown = equity_curve / running_max - 1.0
    max_dd = float(drawdown.min())

    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-9 else 0.0

    wins = returns_net[returns_net > 0]
    losses = returns_net[returns_net < 0]
    win_rate = float(len(wins) / max((returns_net != 0).sum(), 1))
    gross_win = float(wins.sum())
    gross_loss = float(-losses.sum())
    profit_factor = gross_win / gross_loss if gross_loss > 1e-12 else (float("inf") if gross_win > 0 else 0.0)

    return Metrics(
        net_profit_pct=net_profit_pct,
        cagr=float(cagr),
        annual_vol=float(vol),
        sharpe=float(sharpe),
        sortino=float(sortino),
        max_drawdown=max_dd,
        calmar=float(calmar),
        win_rate=win_rate,
        profit_factor=float(min(profit_factor, 10.0)) if np.isfinite(profit_factor) else 10.0,
        turnover=turnover,
    )
