import numpy as np
import pytest

from ai_farm.agent import MoneyMakingAgent
from ai_farm.context import AgentContext
from ai_farm.idea_generation.algorithmic import AlgorithmicIdeaGenerator
from ai_farm.market_data.synthetic import HORIZON_CATALOG, MARKET_CATALOG, PAIR_MARKET_CATALOG, REGIMES, VOL_MARKET_CATALOG
from ai_farm.models import MutationType


def _context(seed=0, generation=1) -> AgentContext:
    return AgentContext(
        generation=generation, market_catalog=MARKET_CATALOG, pair_market_catalog=PAIR_MARKET_CATALOG,
        vol_market_catalog=VOL_MARKET_CATALOG, horizon_catalog=HORIZON_CATALOG, regimes=REGIMES,
        history=(), rng=np.random.default_rng(seed),
    )


def test_fresh_agent_proposes_bounded_idea():
    agent = MoneyMakingAgent("agent-000001", AlgorithmicIdeaGenerator(), generation_born=0, compute_budget=1)
    idea = agent.propose_idea(_context())
    assert idea.author_agent_id == "agent-000001"
    assert idea.mutation_type == MutationType.INIT
    assert idea.parent_idea_ids == ()
    assert idea.market and idea.horizon and idea.template


def test_seeded_agent_mutates_parent_idea():
    parent_agent = MoneyMakingAgent("agent-000001", AlgorithmicIdeaGenerator(), generation_born=0)
    parent_idea = parent_agent.propose_idea(_context(seed=1))

    child = MoneyMakingAgent(
        "agent-000002", AlgorithmicIdeaGenerator(), generation_born=1, compute_budget=3,
        seed_idea=parent_idea, seed_mode="mutate",
    )
    child_idea = child.propose_idea(_context(seed=2, generation=2))
    assert child_idea.parent_idea_ids == (parent_idea.id,)
    assert child_idea.mutation_type != MutationType.INIT
    assert child_idea.mutation_type != MutationType.CROSSOVER


def test_seeded_agent_crosses_over_two_parents():
    a = MoneyMakingAgent("agent-a", AlgorithmicIdeaGenerator(), generation_born=0)
    b = MoneyMakingAgent("agent-b", AlgorithmicIdeaGenerator(), generation_born=0)
    idea_a = a.propose_idea(_context(seed=3))
    idea_b = b.propose_idea(_context(seed=4))

    child = MoneyMakingAgent(
        "agent-c", AlgorithmicIdeaGenerator(), generation_born=1,
        seed_idea=idea_a, seed_idea_b=idea_b, seed_mode="crossover",
    )
    child_idea = child.propose_idea(_context(seed=5, generation=1))
    assert child_idea.mutation_type == MutationType.CROSSOVER
    assert set(child_idea.parent_idea_ids) == {idea_a.id, idea_b.id}


def test_agent_has_no_public_compute_budget_setter():
    agent = MoneyMakingAgent("agent-000001", AlgorithmicIdeaGenerator(), generation_born=0, compute_budget=1)
    assert type(agent).compute_budget.fset is None  # read-only property, no public setter
    with pytest.raises(AttributeError):
        agent.compute_budget = 999
