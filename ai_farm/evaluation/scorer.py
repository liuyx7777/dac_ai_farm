"""The Evaluator: runs every idea through the backtest engine across multiple
synthetic market regimes and produces a ScoreCard.

This module is the farm's "existing platform" evaluation stand-in described
in the spec. It is only ever invoked by ManagerAgent -- Money-Making Agents
have no reference to an Evaluator instance, so they structurally cannot score
their own performance, and every result (pass or fail) that comes out of
``evaluate`` is committed to SharedMemory unconditionally by the Manager, so
failed tests can never be hidden.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from ..backtest import CostModel, Metrics, compute_metrics, run_backtest
from ..config import FarmConfig
from ..market_data import SyntheticMarketProvider
from ..market_data.synthetic import REGIMES
from ..models import Idea
from ..strategies import get_template
from .novelty import novelty_score


@dataclass(frozen=True)
class ScoreCard:
    idea_id: str
    composite: float
    components: Dict[str, float]
    avg_cagr: float
    avg_sharpe: float
    avg_max_drawdown: float
    regime_sharpes: Dict[str, float]
    failed: bool = False
    failure_reason: str = ""


def _clip01(x: float) -> float:
    if np.isnan(x):
        return 0.0
    return float(min(max(x, 0.0), 1.0))


def _ratio_score(numerator: float, denominator: float) -> float:
    if denominator > 0.05:
        return _clip01(numerator / denominator)
    return _clip01(1.0) if numerator > 0.05 else (0.3 if numerator >= 0 else 0.0)


class Evaluator:
    def __init__(
        self,
        config: FarmConfig,
        market_provider: SyntheticMarketProvider,
        baseline_library: List[dict],
        platform_book_fn,
    ):
        self.config = config
        self.market_provider = market_provider
        self.baseline_library = baseline_library
        self.platform_book_fn = platform_book_fn  # (horizon, n) -> pd.Series of returns
        self.cost_model = CostModel(config.commission_bps, config.slippage_bps)

    def evaluate(self, idea: Idea, known_ideas: Iterable[dict]) -> ScoreCard:
        try:
            return self._evaluate(idea, known_ideas)
        except Exception as exc:  # noqa: BLE001 - a failed idea is a *result*, not a crash
            return ScoreCard(
                idea_id=idea.id,
                composite=0.0,
                components={},
                avg_cagr=0.0,
                avg_sharpe=0.0,
                avg_max_drawdown=0.0,
                regime_sharpes={},
                failed=True,
                failure_reason=str(exc),
            )

    def _evaluate(self, idea: Idea, known_ideas: Iterable[dict]) -> ScoreCard:
        template = get_template(idea.template)
        kind = template.data_kind
        frames = self.market_provider.sample_multi_regime(idea.market, idea.horizon, kind=kind, seed_salt=idea.id)

        regime_cagr, regime_sharpe, regime_dd, regime_cost, regime_oos, regime_corr = [], [], [], [], [], []
        stitched_returns: List[pd.Series] = []
        periods_per_year = None

        for regime, frame in frames.items():
            periods_per_year = frame.periods_per_year
            positions = template.generate_positions(frame.prices, idea.params, frame.prices2)
            bt = run_backtest(frame.prices, positions, self.cost_model)
            m = compute_metrics(bt.returns_net, bt.equity_curve, bt.turnover, frame.periods_per_year)

            regime_cagr.append(m.cagr)
            regime_sharpe.append(m.sharpe)
            regime_dd.append(m.max_drawdown)
            stitched_returns.append(bt.returns_net)

            gross_sum = float(bt.returns_gross.sum())
            total_cost = float(self.cost_model.cost_series(bt.positions).sum())
            cost_drag = total_cost / (abs(gross_sum) + total_cost + 1e-6)
            regime_cost.append(1.0 - cost_drag)

            train_frame, test_frame = frame.split(self.config.train_test_split)
            train_pos = template.generate_positions(train_frame.prices, idea.params, train_frame.prices2)
            test_pos = template.generate_positions(test_frame.prices, idea.params, test_frame.prices2)
            train_bt = run_backtest(train_frame.prices, train_pos, self.cost_model)
            test_bt = run_backtest(test_frame.prices, test_pos, self.cost_model)
            train_m = compute_metrics(train_bt.returns_net, train_bt.equity_curve, train_bt.turnover, frame.periods_per_year)
            test_m = compute_metrics(test_bt.returns_net, test_bt.equity_curve, test_bt.turnover, frame.periods_per_year)
            regime_oos.append(_ratio_score(test_m.sharpe, train_m.sharpe))

            book_returns = self.platform_book_fn(idea.horizon, len(bt.returns_net))
            if len(book_returns) == len(bt.returns_net) and bt.returns_net.std() > 1e-9:
                corr = float(np.corrcoef(bt.returns_net.values, book_returns.values)[0, 1])
                if not np.isnan(corr):
                    regime_corr.append(corr)

        avg_cagr = float(np.mean(regime_cagr))
        avg_sharpe = float(np.mean(regime_sharpe))
        avg_dd = float(np.mean(regime_dd))
        avg_cost_score = _clip01(float(np.mean(regime_cost)))
        avg_oos_score = _clip01(float(np.mean(regime_oos)))
        avg_corr = float(np.mean(regime_corr)) if regime_corr else 0.0

        net_profit_score = _clip01(avg_cagr / 0.20)
        risk_adjusted_score = _clip01(avg_sharpe / 1.5)

        sharpe_arr = np.array(regime_sharpe)
        stability_score = _clip01(1.0 - (float(np.std(sharpe_arr)) / (float(np.mean(np.abs(sharpe_arr))) + 1e-6)))

        reproducibility_score = self._reproducibility_score(stitched_returns, periods_per_year)

        candidate = {
            "template": idea.template,
            "category": idea.category.value,
            "market": idea.market,
            "horizon": idea.horizon,
            "params": idea.params,
        }
        references = list(self.baseline_library) + [k for k in known_ideas if k.get("id") != idea.id]
        novelty = _clip01(novelty_score(candidate, references))

        contribution_score = _clip01((1.0 - abs(avg_corr)) * 0.6 + _clip01(avg_sharpe / 1.5) * 0.4)

        weights = self.config.score_weights
        components = {
            "net_profit": net_profit_score,
            "out_of_sample": avg_oos_score,
            "risk_adjusted": risk_adjusted_score,
            "cost_efficiency": avg_cost_score,
            "stability": stability_score,
            "reproducibility": reproducibility_score,
            "novelty": novelty,
            "portfolio_contribution": contribution_score,
        }
        weight_map = {
            "net_profit": weights.net_profit,
            "out_of_sample": weights.out_of_sample,
            "risk_adjusted": weights.risk_adjusted,
            "cost_efficiency": weights.cost_efficiency,
            "stability": weights.stability,
            "reproducibility": weights.reproducibility,
            "novelty": weights.novelty,
            "portfolio_contribution": weights.portfolio_contribution,
        }
        total_weight = sum(weight_map.values()) or 1.0
        composite = _clip01(sum(components[k] * weight_map[k] for k in components) / total_weight)

        return ScoreCard(
            idea_id=idea.id,
            composite=composite,
            components=components,
            avg_cagr=avg_cagr,
            avg_sharpe=avg_sharpe,
            avg_max_drawdown=avg_dd,
            regime_sharpes=dict(zip(frames.keys(), regime_sharpe)),
        )

    def _reproducibility_score(self, stitched_returns: List[pd.Series], periods_per_year: int) -> float:
        if not stitched_returns:
            return 0.0
        all_returns = pd.concat(stitched_returns, ignore_index=True)
        if len(all_returns) < 20 or all_returns.std() < 1e-9:
            return 0.5
        rng = np.random.default_rng(abs(hash(tuple(np.round(all_returns.values[:10], 6)))) % (2**31 - 1))
        boot_sharpes = []
        n = len(all_returns)
        for _ in range(self.config.reproducibility_trials):
            sample = all_returns.sample(n=n, replace=True, random_state=int(rng.integers(0, 2**31 - 1)))
            mean = sample.mean() * periods_per_year
            vol = sample.std(ddof=0) * np.sqrt(periods_per_year)
            boot_sharpes.append(mean / vol if vol > 1e-9 else 0.0)
        boot_sharpes = np.array(boot_sharpes)
        return _clip01(1.0 - (float(np.std(boot_sharpes)) / (float(np.mean(np.abs(boot_sharpes))) + 1e-6)))
