"""Hybrid generator: try the optional LLM-backed generator first, transparently
fall back to the deterministic algorithmic generator on any failure (missing
API key, network error, malformed model output, unknown template name, ...).

This is what lets the farm be described as "AI-driven" when a key is present,
while still running fully offline and deterministically when it isn't.
"""
from __future__ import annotations

import logging
from typing import Optional

from ..context import AgentContext
from ..models import Idea, MutationType
from .algorithmic import AlgorithmicIdeaGenerator
from .base import IdeaGenerator

logger = logging.getLogger("ai_farm.idea_generation")


class HybridIdeaGenerator(IdeaGenerator):
    def __init__(self, algorithmic: AlgorithmicIdeaGenerator, llm: Optional[IdeaGenerator] = None):
        self._algorithmic = algorithmic
        self._llm = llm

    def propose(self, agent_id: str, context: AgentContext) -> Idea:
        if self._llm is not None:
            try:
                return self._llm.propose(agent_id, context)
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM idea generation failed, falling back to algorithmic: %s", exc)
        return self._algorithmic.propose(agent_id, context)

    def mutate(self, agent_id: str, parent: Idea, context: AgentContext, mutation_type: MutationType) -> Idea:
        if self._llm is not None:
            try:
                return self._llm.mutate(agent_id, parent, context, mutation_type)
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM idea mutation failed, falling back to algorithmic: %s", exc)
        return self._algorithmic.mutate(agent_id, parent, context, mutation_type)

    def crossover(self, agent_id: str, idea_a: Idea, idea_b: Idea, context: AgentContext) -> Idea:
        if self._llm is not None:
            try:
                return self._llm.crossover(agent_id, idea_a, idea_b, context)
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM idea crossover failed, falling back to algorithmic: %s", exc)
        return self._algorithmic.crossover(agent_id, idea_a, idea_b, context)
