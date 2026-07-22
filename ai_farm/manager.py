"""The Manager Agent: the only privileged actor in the farm.

Per the spec, the existing Manager Agent (not part of the farm's population)
decides which agents survive, which reproduce, and which ideas are passed to
the rest of the platform. This module is that decision-maker. It is the only
code in the repository ever constructed with ``Role.MANAGER`` and the only
code that talks to SurvivalBar.update, SharedMemory.commit,
ResourceAllocator.allocate, and PlatformHandoff.submit.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .agent import MoneyMakingAgent
from .config import FarmConfig
from .context import AgentContext
from .evaluation import Evaluator, ScoreCard, SurvivalBar
from .idea_generation import AlgorithmicIdeaGenerator, HybridIdeaGenerator, IdeaGenerator
from .market_data import HORIZON_CATALOG, MARKET_CATALOG, PAIR_MARKET_CATALOG, REGIMES, VOL_MARKET_CATALOG
from .market_data.synthetic import SyntheticMarketProvider
from .memory import MemoryEntry, SharedMemory
from .models import Idea, new_agent_id
from .permissions import Role
from .platform_interface import BASELINE_PLATFORM_LIBRARY, PlatformHandoff, baseline_book_returns
from .resources import ResourceAllocator


@dataclass
class LeaderboardRow:
    agent_id: str
    idea_id: str
    template: str
    market: str
    horizon: str
    composite: float
    survived: bool
    mutation_type: str
    rationale: str


@dataclass
class GenerationReport:
    generation: int
    bar_threshold: float
    is_stress_generation: bool
    population_size: int
    num_survivors: int
    num_deaths: int
    num_submitted_to_platform: int
    leaderboard: List[LeaderboardRow]

    def render(self) -> str:
        lines = [
            f"\n=== Generation {self.generation} ===",
            f"survival bar: {self.bar_threshold:.3f}" + (" (STRESS TEST)" if self.is_stress_generation else ""),
            f"population: {self.population_size}  survivors: {self.num_survivors}  "
            f"deaths: {self.num_deaths}  submitted-to-platform: {self.num_submitted_to_platform}",
            f"{'agent':<12}{'idea':<12}{'template':<22}{'market':<22}{'horizon':<10}{'score':>7}  result",
        ]
        for row in sorted(self.leaderboard, key=lambda r: r.composite, reverse=True):
            lines.append(
                f"{row.agent_id:<12}{row.idea_id:<12}{row.template:<22}{row.market:<22}{row.horizon:<10}"
                f"{row.composite:>7.3f}  {'SURVIVE' if row.survived else 'die'}"
            )
        return "\n".join(lines)


class ManagerAgent:
    def __init__(self, config: FarmConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.generation = 0

        self.survival_bar = SurvivalBar(
            initial_floor=config.initial_bar_floor,
            percentile=config.survival_percentile,
            ratchet_every=config.bar_ratchet_every,
            ratchet_amount=config.bar_ratchet_amount,
            stress_every=config.bar_stress_every,
            stress_bonus=config.bar_stress_bonus,
        )
        self.resource_allocator = ResourceAllocator(config.base_compute_budget, config.elite_compute_multiplier)
        self.shared_memory = SharedMemory(path=config.memory_path)
        self.platform_handoff = PlatformHandoff()
        self.market_provider = SyntheticMarketProvider(seed=config.seed)
        self.evaluator = Evaluator(
            config=config,
            market_provider=self.market_provider,
            baseline_library=BASELINE_PLATFORM_LIBRARY,
            platform_book_fn=baseline_book_returns,
        )

        self._llm_generator: Optional[IdeaGenerator] = self._try_build_llm_generator()
        self.population: List[MoneyMakingAgent] = self._spawn_initial_population()

    # -- idea-engine wiring ------------------------------------------------

    def _try_build_llm_generator(self) -> Optional[IdeaGenerator]:
        if self.config.idea_engine not in ("hybrid", "llm"):
            return None
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return None
        try:
            from .idea_generation.llm import LLMIdeaGenerator

            return LLMIdeaGenerator()
        except Exception:
            return None

    def _make_generator(self) -> IdeaGenerator:
        algo = AlgorithmicIdeaGenerator()
        if self.config.idea_engine == "algorithmic":
            return algo
        if self.config.idea_engine == "llm":
            return self._llm_generator or algo
        return HybridIdeaGenerator(algo, self._llm_generator)

    def _spawn_initial_population(self) -> List[MoneyMakingAgent]:
        return [
            MoneyMakingAgent(
                new_agent_id(),
                self._make_generator(),
                generation_born=0,
                compute_budget=self.config.base_compute_budget,
            )
            for _ in range(self.config.population_size)
        ]

    def _build_context(self) -> AgentContext:
        history = self.shared_memory.public_history(limit=40)
        return AgentContext(
            generation=self.generation,
            market_catalog=MARKET_CATALOG,
            pair_market_catalog=PAIR_MARKET_CATALOG,
            vol_market_catalog=VOL_MARKET_CATALOG,
            horizon_catalog=HORIZON_CATALOG,
            regimes=REGIMES,
            history=history,
            rng=self.rng,
        )

    # -- the generation loop -------------------------------------------------

    def run_generation(self) -> GenerationReport:
        self.generation += 1
        context = self._build_context()

        known_idea_dicts = [
            {
                "id": i.id, "template": i.template, "category": i.category.value,
                "market": i.market, "horizon": i.horizon, "params": i.params,
            }
            for i in self.shared_memory.all_ideas()
        ]

        results: List[Tuple[MoneyMakingAgent, Idea, ScoreCard]] = []
        for agent in self.population:
            best: Optional[Tuple[Idea, ScoreCard]] = None
            for _ in range(agent.compute_budget):
                idea = agent.propose_idea(context)
                scorecard = self.evaluator.evaluate(idea, known_idea_dicts)
                if best is None or scorecard.composite > best[1].composite:
                    best = (idea, scorecard)
            results.append((agent, best[0], best[1]))

        scores = [sc.composite for _, _, sc in results]
        bar_state = self.survival_bar.update(scores, self.generation, caller=Role.MANAGER)

        leaderboard: List[LeaderboardRow] = []
        num_submitted = 0
        for agent, idea, scorecard in results:
            survived = self.survival_bar.is_survivor(scorecard.composite)
            agent.alive = survived
            self.shared_memory.commit(
                MemoryEntry(idea, scorecard, survived, self.generation, agent.id),
                caller=Role.MANAGER,
            )
            if survived and scorecard.composite >= self.config.platform_submission_threshold:
                self.platform_handoff.submit(idea, scorecard, self.generation, caller=Role.MANAGER)
                num_submitted += 1
            leaderboard.append(
                LeaderboardRow(
                    agent_id=agent.id, idea_id=idea.id, template=idea.template, market=idea.market,
                    horizon=idea.horizon, composite=scorecard.composite, survived=survived,
                    mutation_type=idea.mutation_type.value, rationale=idea.rationale,
                )
            )

        survivors = [(a, i, sc) for a, i, sc in results if self.survival_bar.is_survivor(sc.composite)]
        self.population = self._reproduce(survivors)

        return GenerationReport(
            generation=self.generation,
            bar_threshold=bar_state.effective_threshold,
            is_stress_generation=bar_state.is_stress_generation,
            population_size=len(results),
            num_survivors=len(survivors),
            num_deaths=len(results) - len(survivors),
            num_submitted_to_platform=num_submitted,
            leaderboard=leaderboard,
        )

    def _reproduce(self, survivors: List[Tuple[MoneyMakingAgent, Idea, ScoreCard]]) -> List[MoneyMakingAgent]:
        survivors = sorted(survivors, key=lambda t: t[2].composite, reverse=True)
        elite_count = max(1, int(round(len(survivors) * self.config.elite_fraction))) if survivors else 0
        elites = survivors[:elite_count]

        budgets = {}
        if elites:
            budgets = self.resource_allocator.allocate([a.id for a, _, _ in elites], caller=Role.MANAGER)

        next_population: List[MoneyMakingAgent] = []

        # Elites survive into the next generation and keep working their own
        # lineage with a boosted compute budget (more mutation trials/generation).
        for agent, idea, _sc in elites:
            agent._manager_set_compute_budget(budgets.get(agent.id, agent.compute_budget))
            agent._seed_idea = idea
            agent._seed_idea_b = None
            agent._seed_mode = "mutate"
            next_population.append(agent)

        target_size = self.config.population_size
        immigrant_slots = max(1, int(round(target_size * self.config.immigrant_fraction)))

        while elites and len(next_population) < target_size - immigrant_slots:
            if len(elites) >= 2 and self.rng.random() < self.config.crossover_rate:
                idx_a, idx_b = self.rng.choice(len(elites), size=2, replace=False)
                parent_a, idea_a, _ = elites[int(idx_a)]
                parent_b, idea_b, _ = elites[int(idx_b)]
                child = MoneyMakingAgent(
                    new_agent_id(), self._make_generator(), generation_born=self.generation,
                    compute_budget=self.config.base_compute_budget,
                    parent_agent_ids=(parent_a.id, parent_b.id),
                    seed_idea=idea_a, seed_idea_b=idea_b, seed_mode="crossover",
                )
            else:
                idx = int(self.rng.integers(0, len(elites)))
                parent, idea, _ = elites[idx]
                child = MoneyMakingAgent(
                    new_agent_id(), self._make_generator(), generation_born=self.generation,
                    compute_budget=self.config.base_compute_budget,
                    parent_agent_ids=(parent.id,),
                    seed_idea=idea, seed_mode="mutate",
                )
            next_population.append(child)

        # Fresh immigrants keep the farm from converging prematurely.
        while len(next_population) < target_size:
            next_population.append(
                MoneyMakingAgent(
                    new_agent_id(), self._make_generator(), generation_born=self.generation,
                    compute_budget=self.config.base_compute_budget,
                )
            )

        return next_population

    def final_summary(self) -> str:
        submissions = self.platform_handoff.log()
        lines = [
            f"\n=== Farm run complete: {self.generation} generations, "
            f"{len(self.shared_memory)} ideas tested, current survival bar "
            f"{self.survival_bar.current.effective_threshold:.3f} ===",
            f"Ideas handed off to the platform for Risk/Execution/Audit review: {len(submissions)}",
        ]
        for sub in sorted(submissions, key=lambda s: s.scorecard.composite, reverse=True)[:10]:
            lines.append(
                f"  gen {sub.generation:>2}  {sub.idea.template:<22} {sub.idea.market:<22} "
                f"{sub.idea.horizon:<10} score={sub.scorecard.composite:.3f}  {sub.idea.rationale}"
            )
        return "\n".join(lines)
