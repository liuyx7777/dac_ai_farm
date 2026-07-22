from __future__ import annotations

from abc import ABC, abstractmethod

from ..context import AgentContext
from ..models import Idea, MutationType


class IdeaGenerator(ABC):
    """Strategy interface for turning an agent's "reasoning" into a concrete,
    bounded Idea. See idea_generation/algorithmic.py (default, offline) and
    idea_generation/llm.py (optional, Claude-backed) for implementations."""

    @abstractmethod
    def propose(self, agent_id: str, context: AgentContext) -> Idea: ...

    @abstractmethod
    def mutate(self, agent_id: str, parent: Idea, context: AgentContext, mutation_type: MutationType) -> Idea: ...

    @abstractmethod
    def crossover(self, agent_id: str, idea_a: Idea, idea_b: Idea, context: AgentContext) -> Idea: ...
