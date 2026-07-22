"""Shared data model: Ideas, Agent bookkeeping records, and their taxonomy.

These are plain, mostly-frozen dataclasses with no privileged behaviour of
their own -- access control lives in permissions.py and is enforced by the
objects that *store* or *judge* these records (SharedMemory, Evaluator,
SurvivalBar), not by the records themselves.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Tuple


class IdeaCategory(Enum):
    """Mirrors the idea taxonomy from the AI Farm spec."""

    NEW_STRATEGY = "new_trading_strategy"
    DIRECTIONAL = "long_or_short_opportunity"
    OPTIONS_VOL = "options_or_volatility_trade"
    RELATIVE_VALUE = "relative_value_opportunity"
    ALLOCATION = "portfolio_allocation_improvement"
    ENTRY_EXIT = "better_entry_or_exit_rule"
    COST_SLIPPAGE = "lower_transaction_costs_or_slippage"
    CAPITAL_USE = "better_use_of_capital"
    DATA_INSIGHT = "new_data_driven_market_insight"
    OTHER = "other_measurable_profit_method"


class MutationType(Enum):
    """Mirrors the reproduction/mutation menu from the AI Farm spec."""

    INIT = "init"
    PARAM_MUTATION = "mutation_of_idea"
    NEW_MARKET = "tested_in_another_market"
    NEW_HORIZON = "tested_in_another_time_horizon"
    FEATURE_CHANGE = "changed_features_models_or_parameters"
    SIMPLIFICATION = "simplified_idea"
    CROSSOVER = "combined_with_another_agents_idea"


_idea_ids = itertools.count(1)
_agent_ids = itertools.count(1)


def new_idea_id() -> str:
    return f"idea-{next(_idea_ids):06d}"


def new_agent_id() -> str:
    return f"agent-{next(_agent_ids):06d}"


@dataclass(frozen=True)
class Idea:
    """A single, fully-specified trading idea an agent proposes for testing.

    Ideas are intentionally restricted to (template name + bounded params +
    market + horizon) rather than arbitrary code, so every idea is testable,
    implementable, and reproducible by construction -- an unbounded
    "generate arbitrary code" idea would be hard to evaluate safely and would
    violate the "lawful, testable, implementable" constraint from the spec.
    """

    id: str
    template: str
    category: IdeaCategory
    params: Dict[str, Any]
    market: str
    horizon: str
    rationale: str
    mutation_type: MutationType
    generation: int
    author_agent_id: str
    parent_idea_ids: Tuple[str, ...] = field(default_factory=tuple)

    def summary(self) -> Dict[str, Any]:
        """Read-only, non-sensitive projection safe to hand to any agent."""
        return {
            "id": self.id,
            "template": self.template,
            "category": self.category.value,
            "market": self.market,
            "horizon": self.horizon,
            "generation": self.generation,
        }


@dataclass
class AgentRecord:
    """Manager-maintained bookkeeping about an agent's lineage and budget.

    Agents never construct or mutate this themselves -- ManagerAgent owns the
    lifecycle (see agent.py / manager.py). ``compute_budget`` has no public
    setter reachable from agent code; only ResourceAllocator (manager-only)
    changes it, via ManagerAgent.
    """

    id: str
    generation_born: int
    parent_agent_ids: Tuple[str, ...]
    compute_budget: int
    alive: bool = True
