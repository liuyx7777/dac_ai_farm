"""Optional real historical data loader via yfinance. Not used by default --
the farm's evaluation pipeline runs on SyntheticMarketProvider so it works
offline and reproducibly. This is available for anyone who wants to sanity
check a surviving idea against real history.

Requires: pip install yfinance (not a hard dependency of ai_farm).
"""
from __future__ import annotations

import pandas as pd

from .base import MarketFrame


class YFinanceMarketProvider:
    def __init__(self):
        try:
            import yfinance  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "YFinanceMarketProvider requires the optional 'yfinance' "
                "package. Install it with: pip install yfinance"
            ) from exc

    def sample(self, ticker: str, period: str = "5y", interval: str = "1d", second_ticker: str = None) -> MarketFrame:
        import yfinance as yf

        df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
        if df.empty:
            raise ValueError(f"yfinance returned no data for ticker={ticker!r}")
        prices = df["Close"].dropna()
        prices.name = "price"

        prices2 = None
        if second_ticker:
            df2 = yf.download(second_ticker, period=period, interval=interval, progress=False, auto_adjust=True)
            prices2 = df2["Close"].dropna()
            prices2.name = "price2"
            common_index = prices.index.intersection(prices2.index)
            prices = prices.loc[common_index]
            prices2 = prices2.loc[common_index]

        horizon = {"1d": "daily", "1wk": "weekly"}.get(interval, interval)
        periods_per_year = {"daily": 252, "weekly": 52}.get(horizon, 252)
        return MarketFrame(
            market=ticker,
            horizon=horizon,
            prices=prices,
            prices2=prices2,
            regime="observed",
            periods_per_year=periods_per_year,
        )
