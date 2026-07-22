"""Concrete strategy templates.

Each template is a small, bounded rule family. Together they span the idea
taxonomy from the spec (directional, relative-value, volatility, allocation,
entry/exit). None of them constitute investment advice; they exist to give
Money-Making Agents something concrete, cheap, and safe to backtest.

VolRiskPremiumTemplate is explicitly a *stylized* volatility-trade proxy, not
a real options pricing model -- see its docstring.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from ..models import IdeaCategory
from .base import StrategyTemplate


class MomentumTemplate(StrategyTemplate):
    name = "momentum"
    categories = (IdeaCategory.NEW_STRATEGY, IdeaCategory.DIRECTIONAL)
    param_schema = {
        "lookback": (5, 120, "int"),
        "threshold": (0.0, 0.05, "float"),
    }

    def generate_positions(self, prices, params, prices2=None):
        lookback = int(params["lookback"])
        threshold = float(params["threshold"])
        roll_return = prices.pct_change(lookback)
        signal = np.sign(roll_return)
        signal = signal.where(roll_return.abs() > threshold, 0.0)
        return self._clip_position(signal)


class MeanReversionTemplate(StrategyTemplate):
    name = "mean_reversion"
    categories = (IdeaCategory.NEW_STRATEGY, IdeaCategory.ENTRY_EXIT)
    param_schema = {
        "lookback": (5, 60, "int"),
        "z_entry": (0.5, 3.0, "float"),
    }

    def generate_positions(self, prices, params, prices2=None):
        lookback = int(params["lookback"])
        z_entry = float(params["z_entry"])
        mean = prices.rolling(lookback).mean()
        std = prices.rolling(lookback).std().replace(0, np.nan)
        z = (prices - mean) / std
        raw = -(z / 2.0).clip(-1.0, 1.0)
        signal = raw.where(z.abs() > z_entry, 0.0)
        return self._clip_position(signal)


class VolatilityBreakoutTemplate(StrategyTemplate):
    name = "volatility_breakout"
    categories = (IdeaCategory.ENTRY_EXIT, IdeaCategory.DIRECTIONAL)
    param_schema = {
        "lookback": (10, 80, "int"),
        "band_mult": (0.5, 3.0, "float"),
    }

    def generate_positions(self, prices, params, prices2=None):
        lookback = int(params["lookback"])
        band_mult = float(params["band_mult"])
        mean = prices.rolling(lookback).mean()
        std = prices.rolling(lookback).std()
        upper = mean + band_mult * std
        lower = mean - band_mult * std
        signal = pd.Series(0.0, index=prices.index)
        signal = signal.mask(prices > upper, 1.0)
        signal = signal.mask(prices < lower, -1.0)
        return self._clip_position(signal)


class PairsRelativeValueTemplate(StrategyTemplate):
    """Trades a mean-reverting spread. In practice the market data layer hands
    this template an already-market-neutral spread series as ``prices`` (see
    market_data/synthetic.py); ``prices2`` is used opportunistically to
    recompute a log-ratio spread when a genuine second leg is available."""

    name = "pairs_relative_value"
    categories = (IdeaCategory.RELATIVE_VALUE,)
    param_schema = {
        "lookback": (10, 90, "int"),
        "z_entry": (0.5, 3.0, "float"),
    }
    needs_pair = True
    data_kind = "spread"

    def generate_positions(self, prices, params, prices2=None):
        lookback = int(params["lookback"])
        z_entry = float(params["z_entry"])
        if prices2 is not None:
            spread = np.log(prices) - np.log(prices2)
        else:
            spread = prices
        mean = spread.rolling(lookback).mean()
        std = spread.rolling(lookback).std().replace(0, np.nan)
        z = (spread - mean) / std
        raw = -(z / 2.0).clip(-1.0, 1.0)
        signal = raw.where(z.abs() > z_entry, 0.0)
        return self._clip_position(signal)


class VolTargetAllocationTemplate(StrategyTemplate):
    """A momentum core with inverse-volatility position sizing -- represents
    "portfolio allocation improvement" / "better use of capital": the same
    directional view is expressed with a capital-efficient, risk-normalized
    size instead of a fixed bet."""

    name = "vol_target_allocation"
    categories = (IdeaCategory.ALLOCATION, IdeaCategory.CAPITAL_USE)
    param_schema = {
        "mom_lookback": (5, 60, "int"),
        "vol_lookback": (10, 60, "int"),
        "target_vol": (0.05, 0.40, "float"),
    }

    def generate_positions(self, prices, params, prices2=None):
        mom_lookback = int(params["mom_lookback"])
        vol_lookback = int(params["vol_lookback"])
        target_vol = float(params["target_vol"])
        returns = prices.pct_change()
        direction = np.sign(prices.pct_change(mom_lookback))
        realized_vol = (returns.rolling(vol_lookback).std() * np.sqrt(252)).replace(0, np.nan)
        size = (target_vol / realized_vol).clip(upper=1.5).fillna(0.0)
        signal = direction * size
        return self._clip_position(signal)


class VolRiskPremiumTemplate(StrategyTemplate):
    """Stylized, simplified volatility-trade proxy -- NOT a real options
    pricing or Greeks model. It sizes exposure to a pre-built short-vol carry
    return stream (see market_data.synthetic.sample_short_vol_carry) using a
    realized-vol term-structure signal (slow vs fast realized vol) as a proxy
    for "is the volatility risk premium currently rich". Exposure is
    long-only in [0, 1] since this proxy stream already embeds the short-vol
    payoff shape (small steady drift, occasional sharp drawdowns)."""

    name = "vol_risk_premium"
    categories = (IdeaCategory.OPTIONS_VOL,)
    data_kind = "vol_carry"
    param_schema = {
        "fast_lookback": (5, 20, "int"),
        "slow_lookback": (20, 90, "int"),
        "richness_threshold": (0.0, 0.08, "float"),
    }

    def generate_positions(self, prices, params, prices2=None):
        fast_lookback = int(params["fast_lookback"])
        slow_lookback = int(params["slow_lookback"])
        threshold = float(params["richness_threshold"])
        returns = prices.pct_change()
        fast_vol = returns.rolling(fast_lookback).std() * np.sqrt(252)
        slow_vol = returns.rolling(slow_lookback).std() * np.sqrt(252)
        richness = (slow_vol - fast_vol).fillna(0.0)
        size = (richness / max(threshold, 1e-6)).clip(0.0, 1.0)
        signal = size.where(richness > threshold, 0.0)
        return self._clip_position(signal)
