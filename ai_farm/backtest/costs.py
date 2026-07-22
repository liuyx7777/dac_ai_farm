from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class CostModel:
    """Simple, realistic-enough transaction cost model: a commission plus a
    slippage haircut, both in basis points of notional, charged on turnover
    (the change in position size each bar)."""

    commission_bps: float = 1.0
    slippage_bps: float = 2.0

    def cost_series(self, positions: pd.Series) -> pd.Series:
        turnover = positions.diff().abs()
        turnover.iloc[0] = abs(positions.iloc[0]) if len(positions) else 0.0
        return turnover * (self.commission_bps + self.slippage_bps) / 1e4
