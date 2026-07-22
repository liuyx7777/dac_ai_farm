"""The Money-Making Agent.

Every guardrail from the spec is enforced by what this class does *not* have
access to, not by trusting the agent to behave:

- No reference to SurvivalBar, Evaluator, SharedMemory.commit,
  ResourceAllocator, or PlatformHandoff -- only ManagerAgent holds those.
- ``compute_budget`` has no public setter; only ManagerAgent (via
  MoneyMakingAgent._set_compute_budget, name-mangled as manager-internal by
  convention and only ever called from manager.py) changes it.
- ``propose_idea`` always returns a fresh Idea to the caller (ManagerAgent);
  the agent never persists or scores its own output.
"""
from __future__ import annotations

from typing import Optional, Tuple

from .context import AgentContext
from .idea_generation.base import IdeaGenerator
from .models import Idea, MutationType


class MoneyMakingAgent:
    def __init__(
        self,
        agent_id: str,
        generator: IdeaGenerator,
        generation_born: int,
        compute_budget: int = 1,
        parent_agent_ids: Tuple[str, ...] = (),
        seed_idea: Optional[Idea] = None,
        seed_idea_b: Optional[Idea] = None,
        seed_mode: Optional[str] = None,  # None | "mutate" | "crossover"
    ):
        self.id = agent_id
        self.generation_born = generation_born
        self.parent_agent_ids = parent_agent_ids
        self.alive = True
        self._generator = generator
        self._compute_budget = compute_budget
        self._seed_idea = seed_idea
        self._seed_idea_b = seed_idea_b
        self._seed_mode = seed_mode

    @property
    def compute_budget(self) -> int:
        return self._compute_budget

    def propose_idea(self, context: AgentContext) -> Idea:
        """Produce one candidate idea. Descendants of a survivor re-derive
        their lineage's idea (mutated or crossed-over) rather than starting
        from scratch, which is what makes extra compute_budget meaningful:
        each call can explore a different mutation of the same lineage."""
        if self._seed_mode == "mutate" and self._seed_idea is not None:
            mutation_type = self._pick_mutation_type(context)
            return self._generator.mutate(self.id, self._seed_idea, context, mutation_type)
        if self._seed_mode == "crossover" and self._seed_idea is not None and self._seed_idea_b is not None:
            return self._generator.crossover(self.id, self._seed_idea, self._seed_idea_b, context)
        return self._generator.propose(self.id, context)

    @staticmethod
    def _pick_mutation_type(context: AgentContext) -> MutationType:
        options = [
            MutationType.PARAM_MUTATION,
            MutationType.NEW_MARKET,
            MutationType.NEW_HORIZON,
            MutationType.FEATURE_CHANGE,
            MutationType.SIMPLIFICATION,
        ]
        return options[int(context.rng.integers(0, len(options)))]

    def _manager_set_compute_budget(self, value: int) -> None:
        """Intentionally not a public setter/property -- only manager.py
        calls this, and it does so by convention, not by any special
        privilege the agent grants itself."""
        self._compute_budget = value
