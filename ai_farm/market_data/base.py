from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass
class MarketFrame:
    """A tradable price series (and optional second leg) for one market/horizon/regime."""

    market: str
    horizon: str
    prices: pd.Series
    prices2: Optional[pd.Series] = None
    regime: str = "unspecified"
    periods_per_year: int = 252

    def split(self, frac: float) -> "tuple[MarketFrame, MarketFrame]":
        n = len(self.prices)
        cut = max(2, int(n * frac))
        train = MarketFrame(
            self.market, self.horizon, self.prices.iloc[:cut],
            None if self.prices2 is None else self.prices2.iloc[:cut], self.regime,
            self.periods_per_year,
        )
        test = MarketFrame(
            self.market, self.horizon, self.prices.iloc[cut:],
            None if self.prices2 is None else self.prices2.iloc[cut:], self.regime,
            self.periods_per_year,
        )
        return train, test
