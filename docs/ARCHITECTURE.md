# Architecture

This document maps the AI Farm spec onto the code in `ai_farm/` and explains
the design decisions that weren't fully determined by the spec.

## Module map

```
ai_farm/
  permissions.py        Role / GovernanceError / @manager_only -- the access-control layer
  models.py              Idea, AgentRecord, IdeaCategory, MutationType
  context.py              AgentContext -- the only object a Money-Making Agent ever sees
  config.py                FarmConfig, ScoreWeights -- every tunable knob for a run

  strategies/              Bounded rule families ("templates") agents choose params for
    base.py                 StrategyTemplate ABC (random/mutate/simplify params)
    templates.py             momentum, mean_reversion, volatility_breakout,
                              pairs_relative_value, vol_target_allocation, vol_risk_premium

  idea_generation/          Turns "agent reasoning" into a concrete Idea
    algorithmic.py            Default: deterministic template pick + param search/mutation
    llm.py                    Optional: Claude proposes template+params (validated, clipped)
    hybrid.py                 Tries LLM, falls back to algorithmic on any failure

  market_data/               Data agents' ideas get tested against
    synthetic.py               Default: offline, seeded GBM/OU/jump processes, 6 regimes
    real.py                     Optional: yfinance loader for sanity-checking survivors

  backtest/                  Idea -> P&L
    engine.py                   Vectorized, lookahead-free position -> return conversion
    costs.py                     Commission + slippage cost model
    metrics.py                    Sharpe, Sortino, CAGR, max drawdown, etc.

  evaluation/                 Idea + backtest results -> a survival decision
    scorer.py                    Evaluator: runs the 8-component ScoreCard (manager-only use)
    survival.py                   SurvivalBar: the manager-only, monotonically-rising bar
    novelty.py                     Similarity vs. platform baseline + farm history

  memory/shared_memory.py    Append-only log of every idea + verdict (manager-only writes)
  resources.py                 ResourceAllocator: manager-only compute-budget allocation
  platform_interface.py        PlatformHandoff: one-way farm -> platform boundary (a stub)
  agent.py                      MoneyMakingAgent
  manager.py                     ManagerAgent: owns the whole generation loop
  cli.py                          `python -m ai_farm.cli`
```

## One generation, step by step

1. **`ManagerAgent._build_context()`** builds an `AgentContext`: the market/
   horizon/regime catalogs, a read-only slice of shared-memory history, and a
   shared RNG. This is the *only* object handed to agents.
2. For each agent, for `agent.compute_budget` trials: `agent.propose_idea(context)`
   returns an `Idea`. The Manager immediately runs it through
   `Evaluator.evaluate` (backtests across all 6 synthetic regimes, out-of-
   sample split, cost model, novelty, reproducibility bootstrap, correlation
   to a baseline "platform book") and keeps the agent's best-scoring idea.
3. `SurvivalBar.update(scores, generation, caller=Role.MANAGER)` computes this
   generation's effective threshold (see "Survival bar" below).
4. Every agent's best `(idea, scorecard, survived)` triple is written to
   `SharedMemory` **unconditionally** — there is no code path that skips a
   losing result.
5. Ideas that survive *and* clear a higher `platform_submission_threshold`
   are handed to `PlatformHandoff.submit` — the farm's output.
6. `ManagerAgent._reproduce(survivors)` builds next generation's population:
   elites carry over (continuing to mutate their own best idea, with a
   boosted compute budget from `ResourceAllocator`), new agents are spawned
   from elites via mutation or crossover, and a small immigrant fraction is
   spawned fresh to preserve exploration.

## Guardrail implementation

The spec's "agents must not be allowed to..." list is enforced two ways:

1. **Structural (primary).** `AgentContext` and `MoneyMakingAgent` hold no
   reference to `SurvivalBar`, `Evaluator`, `SharedMemory` (beyond its
   read-only `public_history`), `ResourceAllocator`, or `PlatformHandoff`.
   There is no path from agent code to any of those objects.
2. **Explicit (defense in depth).** `SurvivalBar.update`, `SharedMemory.commit`,
   `ResourceAllocator.allocate`, and `PlatformHandoff.submit` are all
   decorated with `@manager_only` (`ai_farm/permissions.py`) and raise
   `GovernanceError` unless called with `caller=Role.MANAGER`. Only
   `ManagerAgent` ever constructs that role. See `tests/test_permissions.py`.

| Spec guardrail | How it's enforced |
|---|---|
| Change the survival bar | `SurvivalBar.update` is `@manager_only`; the floor is also monotonically non-decreasing in code |
| Score their own performance | Agents never get an `Evaluator` reference; `evaluate()` is only called from `ManagerAgent.run_generation` |
| Allocate themselves more resources | `compute_budget` has no public setter; `ResourceAllocator.allocate` is `@manager_only` |
| Deploy their own ideas / access live trading | No live-trading code exists anywhere in this repo; `PlatformHandoff` is a one-way, append-only, `@manager_only` stub |
| Hide failed tests | `ManagerAgent` commits every scorecard, pass or fail, with no conditional skip |
| Modify evaluation data or results | `SharedMemory.commit` is `@manager_only`; agents only get `public_history()`, which returns plain-dict copies |

## Why ideas are (template + bounded params), not arbitrary code

Letting an agent emit arbitrary strategy code would make "lawful, testable,
implementable" much harder to guarantee mechanically, and would turn every
idea evaluation into an arbitrary-code-execution problem. Instead, an `Idea`
is always `(template name, parameters within that template's schema, market,
horizon)`. This holds even for the optional LLM-backed generator: the model's
JSON output is parsed, the template name is looked up in the vetted registry,
and every parameter is clipped into its schema's bounds before an `Idea` is
constructed (`idea_generation/llm.py::_validate_and_build`).

## Why regimes stand in for "stability across time periods"

`market_data/synthetic.py` defines six regimes (trending bull/bear, mean
reverting, high vol, calm, crash). `Evaluator` always backtests an idea
across *all six*, deterministically seeded from the idea's own id — an agent
cannot cherry-pick an easy regime. The dispersion of per-regime Sharpe ratios
feeds the `stability` score component directly.

## Why `vol_risk_premium` is "stylized"

`VolRiskPremiumTemplate` sizes exposure to a synthetic short-vol carry return
stream (steady small drift, rare sharp drawdowns) using a realized-vol
term-structure signal. It is a simplified proxy for a volatility-selling
trade's payoff shape, not an options pricing or Greeks model — see the
docstring in `ai_farm/strategies/templates.py`.

## Where the farm ends and "the platform" begins

Per the spec, Risk/Data/Execution/Audit agents and live trading already exist
elsewhere and are out of scope for this repository. `platform_interface.py`
is the seam: `PlatformHandoff.submit` is the only thing that leaves the farm,
carrying an `Idea` and its `ScoreCard` for whatever the broader platform does
next. Nothing in this repo places an order or holds credentials.

## Extending the farm

- **New idea category**: add a `StrategyTemplate` subclass in
  `strategies/templates.py`, register it in `strategies/__init__.py`, and
  pick a `data_kind` (`"price"`, `"spread"`, or `"vol_carry"`) so
  `market_data` knows what series to hand it.
- **New data source**: implement something with a `.sample(...) -> MarketFrame`
  method (see `market_data/real.py` for the yfinance example) and wire it
  into `ManagerAgent` if you want it to replace the default synthetic data
  for evaluation (not recommended -- see the reproducibility note below).
- **Real LLM ideation**: `export ANTHROPIC_API_KEY=...` and run with the
  default `--idea-engine hybrid` (or `llm`). No code changes needed.

## A note on reproducibility

The default `SyntheticMarketProvider` seeds every price path from a SHA-256
hash of `(base_seed, market, horizon, regime, kind, idea_id)` — deliberately
*not* Python's built-in `hash()`, which is salted per-process for strings and
would silently break run-to-run reproducibility. Two runs with the same
`--seed` produce bit-identical results.
