"""The guardrails from the spec: agents must not be able to change the
survival bar, allocate themselves resources, write evaluation results, or
submit ideas to the platform. This exercises the explicit enforcement layer
(permissions.manager_only) directly."""
import pytest

from ai_farm.evaluation.scorer import ScoreCard
from ai_farm.evaluation.survival import SurvivalBar
from ai_farm.memory.shared_memory import MemoryEntry, SharedMemory
from ai_farm.models import Idea, IdeaCategory, MutationType
from ai_farm.permissions import GovernanceError, Role
from ai_farm.platform_interface import PlatformHandoff
from ai_farm.resources import ResourceAllocator


def _dummy_idea() -> Idea:
    return Idea(
        id="idea-000001", template="momentum", category=IdeaCategory.DIRECTIONAL,
        params={"lookback": 20, "threshold": 0.01}, market="equity_index", horizon="daily",
        rationale="test", mutation_type=MutationType.INIT, generation=1, author_agent_id="agent-000001",
    )


def _dummy_scorecard() -> ScoreCard:
    return ScoreCard(
        idea_id="idea-000001", composite=0.9, components={}, avg_cagr=0.1,
        avg_sharpe=1.0, avg_max_drawdown=-0.1, regime_sharpes={},
    )


def test_survival_bar_update_rejects_agent_caller():
    bar = SurvivalBar()
    with pytest.raises(GovernanceError):
        bar.update([0.4, 0.5], generation=1)  # default caller=Role.AGENT
    with pytest.raises(GovernanceError):
        bar.update([0.4, 0.5], generation=1, caller=Role.AGENT)


def test_survival_bar_update_allows_manager_caller():
    bar = SurvivalBar()
    state = bar.update([0.4, 0.5], generation=1, caller=Role.MANAGER)
    assert state.generation == 1


def test_shared_memory_commit_rejects_agent_caller():
    memory = SharedMemory()
    entry = MemoryEntry(_dummy_idea(), _dummy_scorecard(), survived=True, generation=1, agent_id="agent-000001")
    with pytest.raises(GovernanceError):
        memory.commit(entry)
    assert len(memory) == 0


def test_shared_memory_commit_allows_manager_caller():
    memory = SharedMemory()
    entry = MemoryEntry(_dummy_idea(), _dummy_scorecard(), survived=True, generation=1, agent_id="agent-000001")
    memory.commit(entry, caller=Role.MANAGER)
    assert len(memory) == 1
    assert memory.public_history()[0]["id"] == "idea-000001"


def test_resource_allocator_rejects_agent_caller():
    allocator = ResourceAllocator()
    with pytest.raises(GovernanceError):
        allocator.allocate(["agent-000001"])


def test_resource_allocator_allows_manager_caller():
    allocator = ResourceAllocator(base_budget=2, elite_multiplier=3)
    budgets = allocator.allocate(["agent-000001", "agent-000002"], caller=Role.MANAGER)
    assert budgets["agent-000001"] >= budgets["agent-000002"] >= 2


def test_platform_handoff_rejects_agent_caller():
    handoff = PlatformHandoff()
    with pytest.raises(GovernanceError):
        handoff.submit(_dummy_idea(), _dummy_scorecard(), generation=1)
    assert handoff.log() == []


def test_platform_handoff_allows_manager_caller():
    handoff = PlatformHandoff()
    handoff.submit(_dummy_idea(), _dummy_scorecard(), generation=1, caller=Role.MANAGER)
    assert len(handoff.log()) == 1
