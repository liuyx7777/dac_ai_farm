import numpy as np
import pandas as pd

from ai_farm.backtest import CostModel, compute_metrics, run_backtest
from ai_farm.strategies.templates import MomentumTemplate


def test_backtest_has_no_lookahead():
    prices = pd.Series([100.0, 110.0, 90.0, 130.0, 80.0])
    positions = pd.Series([1.0, 1.0, 1.0, 1.0, 1.0])
    result = run_backtest(prices, positions, CostModel(0, 0))
    # A position can never earn the return of the bar it was just set on.
    assert result.returns_gross.iloc[0] == 0.0


def test_momentum_profits_on_a_clean_uptrend_net_of_small_costs():
    n = 300
    prices = pd.Series(100 * (1.001 ** np.arange(n)))
    template = MomentumTemplate()
    positions = template.generate_positions(prices, {"lookback": 20, "threshold": 0.0})
    result = run_backtest(prices, positions, CostModel(commission_bps=1.0, slippage_bps=1.0))
    metrics = compute_metrics(result.returns_net, result.equity_curve, result.turnover, periods_per_year=252)
    assert metrics.net_profit_pct > 0
    assert metrics.sharpe > 0


def test_higher_transaction_costs_reduce_net_profit():
    n = 300
    prices = pd.Series(100 * (1.001 ** np.arange(n)) * (1 + 0.002 * np.sin(np.arange(n))))
    template = MomentumTemplate()
    positions = template.generate_positions(prices, {"lookback": 5, "threshold": 0.0})
    cheap = run_backtest(prices, positions, CostModel(commission_bps=0.1, slippage_bps=0.1))
    expensive = run_backtest(prices, positions, CostModel(commission_bps=80.0, slippage_bps=80.0))
    assert cheap.returns_net.sum() > expensive.returns_net.sum()
