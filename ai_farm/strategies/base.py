"""Base class for strategy templates.

A template is a *bounded* rule family (e.g. "momentum with lookback in
[5,120]"). Agents never write arbitrary code; they pick a template and choose
parameters within its schema. This keeps every idea testable, reproducible,
and cheap to backtest, while still covering the whole idea taxonomy in the
spec through the combination of template + category tag + market/horizon.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ..models import IdeaCategory

ParamSchema = Dict[str, Tuple[float, float, str]]  # name -> (low, high, "int"|"float")


class StrategyTemplate(ABC):
    name: str = "base"
    categories: Tuple[IdeaCategory, ...] = (IdeaCategory.OTHER,)
    param_schema: ParamSchema = {}
    needs_pair: bool = False  # True for relative-value/pairs strategies
    data_kind: str = "price"  # "price" | "spread" | "vol_carry" -- tells the market data provider what series to generate

    @abstractmethod
    def generate_positions(
        self,
        prices: pd.Series,
        params: dict,
        prices2: Optional[pd.Series] = None,
    ) -> pd.Series:
        """Return a position series in [-1, 1], same index as ``prices``."""

    def random_params(self, rng: np.random.Generator) -> dict:
        params = {}
        for name, (low, high, kind) in self.param_schema.items():
            if kind == "int":
                params[name] = int(rng.integers(int(low), int(high) + 1))
            else:
                params[name] = float(rng.uniform(low, high))
        return params

    def mutate_params(self, params: dict, rng: np.random.Generator, strength: float = 0.25) -> dict:
        new_params = dict(params)
        for name, (low, high, kind) in self.param_schema.items():
            if name not in params:
                continue
            span = (high - low) * strength
            delta = float(rng.uniform(-span, span))
            val = params[name] + delta
            val = min(max(val, low), high)
            new_params[name] = int(round(val)) if kind == "int" else float(val)
        return new_params

    def simplify_params(self, params: dict) -> dict:
        """Pull every parameter halfway toward the schema midpoint, i.e. fewer
        effective degrees of freedom -- our stand-in for "simplifying the idea"."""
        new_params = dict(params)
        for name, (low, high, kind) in self.param_schema.items():
            if name not in params:
                continue
            mid = (low + high) / 2
            val = params[name] + (mid - params[name]) * 0.5
            new_params[name] = int(round(val)) if kind == "int" else float(val)
        return new_params

    @staticmethod
    def _clip_position(pos: pd.Series) -> pd.Series:
        return pos.clip(-1.0, 1.0).fillna(0.0)
