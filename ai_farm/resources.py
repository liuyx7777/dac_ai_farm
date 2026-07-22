"""Compute-budget allocation. Manager-only: agents must not be able to
allocate themselves more resources. ``MoneyMakingAgent.compute_budget`` has
no public setter reachable from agent code (see agent.py) -- only
ManagerAgent, via this allocator, ever changes it.
"""
from __future__ import annotations

from typing import Dict, List

from .permissions import manager_only


class ResourceAllocator:
    def __init__(self, base_budget: int = 1, elite_multiplier: int = 3):
        self.base_budget = base_budget
        self.elite_multiplier = elite_multiplier

    @manager_only
    def allocate(self, ranked_elite_agent_ids: List[str]) -> Dict[str, int]:
        """More compute (more idea trials per generation) for the strongest
        agents -- the top of the ranking gets the largest multiplier, tapering
        linearly down to a floor of ``base_budget`` for the weakest elite."""
        n = len(ranked_elite_agent_ids)
        budgets: Dict[str, int] = {}
        for rank, agent_id in enumerate(ranked_elite_agent_ids):
            frac = 1.0 - (rank / max(n - 1, 1)) if n > 1 else 1.0
            multiplier = 1 + frac * (self.elite_multiplier - 1)
            budgets[agent_id] = max(self.base_budget, int(round(self.base_budget * multiplier)))
        return budgets
