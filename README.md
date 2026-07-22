# AI Farm

A population of **Money-Making Agents**, each with one objective:

> Discover a new, lawful, testable, and implementable idea that can increase
> a trading platform's net profit.

Agents independently pick a market, a time horizon, and an opportunity type
(directional, relative-value, volatility, allocation, entry/exit, ...),
propose an idea, and get it backtested. A **Manager Agent** evaluates every
idea against a survival bar that only ever rises, decides who survives and
reproduces, and hands the strongest, most novel ideas off to the rest of the
platform. This repository implements that farm as a runnable simulation —
see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full design.

**This is a research/simulation framework. It never places a trade, never
holds exchange credentials, and never touches live markets.** Its only output
is a ranked list of backtested ideas for a separate system to evaluate
further — see "Where the farm ends" in the architecture doc.

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m ai_farm.cli --population 12 --generations 6 --seed 7
```

(To run `examples/run_farm.py` or import `ai_farm` from outside the repo
root, install it in editable mode first: `pip install -e .`)

That's it — no API keys, no network access, fully deterministic (same
`--seed` → identical results). You'll see a leaderboard per generation and a
final summary of which ideas were strong enough to hand off to the platform:

```
=== Generation 1 ===
survival bar: 0.350
population: 12  survivors: 5  deaths: 7  submitted-to-platform: 0
agent       idea        template              market            horizon   score  result
agent-000004idea-000008 momentum              commodity_future  weekly    0.486  SURVIVE
...

=== Farm run complete: 6 generations, 72 ideas tested, current survival bar 0.414 ===
Ideas handed off to the platform for Risk/Execution/Audit review: 3
  gen  5  momentum  single_stock  daily  score=0.608  Descendant of idea-000092 (momentum): simplified ...
```

Run the test suite:

```bash
pip install pytest
pytest
```

## Optional: LLM-backed ideation

By default (`--idea-engine hybrid`, the default) agents use a deterministic,
offline algorithmic idea generator. If you set `ANTHROPIC_API_KEY`, agents
will instead ask Claude to brainstorm/mutate ideas — still constrained to a
vetted menu of strategy templates and bounded parameters (see
`idea_generation/llm.py`), so every LLM-sourced idea is exactly as testable
and reproducible as an algorithmic one. Any failure (no key, network error,
malformed output) falls back to the algorithmic generator transparently.

```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-ant-...
python -m ai_farm.cli --idea-engine hybrid
```

## How an idea gets tested

Every idea is `(strategy template, bounded parameters, market, time horizon)`
— never arbitrary code. The `Evaluator` backtests it across six synthetic
market regimes (trending bull/bear, mean-reverting, high-vol, calm, crash)
with realistic transaction costs and an in-sample/out-of-sample split, then
scores it on the eight criteria from the spec:

`net profit`, `out-of-sample performance`, `risk-adjusted return`,
`transaction-cost efficiency`, `stability across regimes`, `reproducibility`
(bootstrap-resampled Sharpe stability), `novelty` (vs. a baseline platform
strategy library and the farm's own history), and `portfolio contribution`
(correlation to a synthetic existing-platform book).

## Survival, reproduction, and the guardrails

- The **survival bar** only ever rises: it ratchets up periodically, tracks
  the population's own improving median, and periodically spikes for a
  "stress test" generation — see `evaluation/survival.py`.
- Agents that clear the bar **survive** and keep working their idea with a
  larger compute budget (more mutation trials per generation, allocated by
  rank). Agents below the bar **die**; nothing about their compute budget or
  survival is agent-controlled.
- The strongest agents produce **descendants** via parameter mutation, a new
  market, a new time horizon, a feature/model swap, simplification, or
  crossover with another survivor's idea (`agent.py`, `manager.py::_reproduce`).
- Every idea's result — pass or fail — is written to an append-only
  **shared memory** (`memory/shared_memory.py`) that future agents can read
  (redacted, read-only) for inspiration.

Per the spec, agents must never change the survival bar, score themselves,
allocate themselves resources, deploy their own ideas, touch live trading,
hide failed tests, or modify evaluation data. This repo enforces that both
structurally (agents are only ever given an `AgentContext` with no reference
to any privileged object) and explicitly (every sensitive operation is
decorated with `@manager_only` and raises `GovernanceError` for any other
caller). See `docs/ARCHITECTURE.md#guardrail-implementation` and
`tests/test_permissions.py`.

## Repository layout

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full module map,
the step-by-step generation loop, and the guardrail-to-code mapping table.

## Disclaimer

Nothing in this repository is investment advice, and none of the strategy
templates (including the "volatility/options" template, which is an
explicitly simplified, stylized proxy — see its docstring) should be treated
as production-ready trading logic. It's a research scaffold for exploring
and scoring ideas, meant to sit upstream of a real platform's Risk, Data,
Execution, and Audit review.
