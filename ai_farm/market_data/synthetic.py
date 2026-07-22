"""Deterministic synthetic market data. No network access, no API keys --
this is the default data source so the whole farm runs offline and
reproducibly out of the box (see market_data/real.py for an optional real
historical-data loader).

Three "kinds" of series are produced, matching StrategyTemplate.data_kind:

- "price": a geometric Brownian motion price path (regular directional/mean-
  reversion/breakout ideas).
- "spread": an Ornstein-Uhlenbeck process around a positive baseline,
  standing in for a market-neutral relative-value spread (pairs ideas).
- "vol_carry": a price path built from small steady positive daily drift
  plus rare sharp negative jumps, standing in for a short-volatility carry
  instrument's payoff shape (vol ideas). This is a stylized proxy, not an
  options pricing model.
"""
from __future__ import annotations

import hashlib
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .base import MarketFrame

MARKET_CATALOG = (
    "equity_index",
    "single_stock",
    "fx_major",
    "crypto_major",
    "commodity_future",
    "rates_future",
)
PAIR_MARKET_CATALOG = (
    "equity_pair_spread",
    "fx_pair_spread",
    "commodity_pair_spread",
)
VOL_MARKET_CATALOG = (
    "equity_vol_carry",
    "rates_vol_carry",
)
HORIZON_CATALOG = ("intraday", "daily", "weekly")
REGIMES = ("trending_bull", "trending_bear", "mean_reverting", "high_vol", "calm", "crash")

_HORIZON_PERIODS_PER_YEAR = {"intraday": 252 * 26, "daily": 252, "weekly": 52}
_HORIZON_N_BARS = {"intraday": 1500, "daily": 750, "weekly": 260}

_PRICE_REGIME_PRESETS = {
    "trending_bull": dict(mu=0.15, sigma=0.18),
    "trending_bear": dict(mu=-0.12, sigma=0.22),
    "mean_reverting": dict(mu=0.02, sigma=0.15),
    "high_vol": dict(mu=0.05, sigma=0.45),
    "calm": dict(mu=0.06, sigma=0.09),
    "crash": dict(mu=-0.35, sigma=0.55),
}
_SPREAD_REGIME_PRESETS = {
    "trending_bull": dict(kappa=0.03, sigma=2.5),
    "trending_bear": dict(kappa=0.03, sigma=2.5),
    "mean_reverting": dict(kappa=0.08, sigma=2.0),
    "high_vol": dict(kappa=0.04, sigma=5.0),
    "calm": dict(kappa=0.06, sigma=1.2),
    "crash": dict(kappa=0.02, sigma=6.0),
}
_VOLCARRY_REGIME_PRESETS = {
    "trending_bull": dict(drift=0.00045, vol=0.005, jump_prob=0.010, jump_size=-0.05),
    "trending_bear": dict(drift=0.00035, vol=0.007, jump_prob=0.020, jump_size=-0.07),
    "mean_reverting": dict(drift=0.00040, vol=0.005, jump_prob=0.012, jump_size=-0.05),
    "high_vol": dict(drift=0.00030, vol=0.010, jump_prob=0.035, jump_size=-0.09),
    "calm": dict(drift=0.00050, vol=0.003, jump_prob=0.005, jump_size=-0.03),
    "crash": dict(drift=0.00010, vol=0.014, jump_prob=0.060, jump_size=-0.15),
}


def _seed_for(base_seed: int, *tags: str) -> int:
    """Deterministic (process-independent) hash -- Python's builtin hash() is
    salted per-process and would silently break run-to-run reproducibility."""
    payload = f"{base_seed}|" + "|".join(str(t) for t in tags)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)


def _gbm_prices(n: int, mu: float, sigma: float, periods_per_year: int, seed: int, s0: float = 100.0) -> pd.Series:
    rng = np.random.default_rng(seed)
    dt = 1.0 / periods_per_year
    shocks = rng.normal((mu - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt), size=n)
    log_prices = np.cumsum(shocks) + np.log(s0)
    return pd.Series(np.exp(log_prices), index=pd.RangeIndex(n), name="price")


def _ou_spread(n: int, kappa: float, sigma: float, periods_per_year: int, seed: int, theta: float = 100.0) -> pd.Series:
    rng = np.random.default_rng(seed)
    dt = 1.0 / periods_per_year
    x = np.empty(n)
    x[0] = theta
    for t in range(1, n):
        x[t] = x[t - 1] + kappa * (theta - x[t - 1]) * dt + sigma * np.sqrt(dt) * rng.normal()
    return pd.Series(x, index=pd.RangeIndex(n), name="spread")


def _vol_carry_prices(n: int, drift: float, vol: float, jump_prob: float, jump_size: float, seed: int, s0: float = 100.0) -> pd.Series:
    rng = np.random.default_rng(seed)
    normal_part = rng.normal(drift, vol, size=n)
    jumps = (rng.random(n) < jump_prob) * (jump_size + rng.normal(0, abs(jump_size) * 0.3, size=n))
    daily_returns = normal_part + jumps
    prices = s0 * np.cumprod(1.0 + daily_returns)
    return pd.Series(prices, index=pd.RangeIndex(n), name="vol_carry")


class SyntheticMarketProvider:
    def __init__(self, seed: int = 0):
        self.base_seed = seed

    def sample(
        self,
        market: str,
        horizon: str,
        regime: str,
        kind: str = "price",
        seed_salt: str = "",
    ) -> MarketFrame:
        periods_per_year = _HORIZON_PERIODS_PER_YEAR.get(horizon, 252)
        n = _HORIZON_N_BARS.get(horizon, 750)
        seed = _seed_for(self.base_seed, market, horizon, regime, kind, seed_salt)

        if kind == "spread":
            preset = _SPREAD_REGIME_PRESETS.get(regime, _SPREAD_REGIME_PRESETS["mean_reverting"])
            prices = _ou_spread(n, preset["kappa"], preset["sigma"], periods_per_year, seed)
        elif kind == "vol_carry":
            preset = _VOLCARRY_REGIME_PRESETS.get(regime, _VOLCARRY_REGIME_PRESETS["calm"])
            prices = _vol_carry_prices(n, preset["drift"], preset["vol"], preset["jump_prob"], preset["jump_size"], seed)
        else:
            preset = _PRICE_REGIME_PRESETS.get(regime, _PRICE_REGIME_PRESETS["calm"])
            prices = _gbm_prices(n, preset["mu"], preset["sigma"], periods_per_year, seed)

        return MarketFrame(market=market, horizon=horizon, prices=prices, regime=regime, periods_per_year=periods_per_year)

    def sample_multi_regime(self, market: str, horizon: str, kind: str = "price", seed_salt: str = "") -> Dict[str, MarketFrame]:
        return {regime: self.sample(market, horizon, regime, kind, seed_salt) for regime in REGIMES}

    def catalog_for_kind(self, kind: str) -> tuple:
        if kind == "spread":
            return PAIR_MARKET_CATALOG
        if kind == "vol_carry":
            return VOL_MARKET_CATALOG
        return MARKET_CATALOG
