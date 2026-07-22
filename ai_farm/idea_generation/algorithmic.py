"""Default, offline idea generator: picks/mutates/combines strategy templates
and their bounded parameters. No network access, fully deterministic given
the context's rng -- this is what makes the whole farm runnable with zero
setup and zero API keys."""
from __future__ import annotations

from typing import Optional

from ..context import AgentContext
from ..market_data.synthetic import MARKET_CATALOG, PAIR_MARKET_CATALOG, VOL_MARKET_CATALOG
from ..models import Idea, MutationType, new_idea_id
from ..strategies import REGISTRY, TEMPLATE_CLASSES, StrategyTemplate, get_template
from .base import IdeaGenerator


def _market_catalog_for(template: StrategyTemplate) -> tuple:
    if template.data_kind == "spread":
        return PAIR_MARKET_CATALOG
    if template.data_kind == "vol_carry":
        return VOL_MARKET_CATALOG
    return MARKET_CATALOG


class AlgorithmicIdeaGenerator(IdeaGenerator):
    def propose(self, agent_id: str, context: AgentContext) -> Idea:
        template = self._pick_template(context)
        params = template.random_params(context.rng)
        market = self._pick_market(template, context)
        horizon = self._pick_horizon(context)
        category = self._pick_category(template, context)
        rationale = (
            f"Randomly initialized a {template.name} idea on {market}/{horizon}: "
            f"explores the '{category.value}' opportunity space with params {params}."
        )
        return Idea(
            id=new_idea_id(),
            template=template.name,
            category=category,
            params=params,
            market=market,
            horizon=horizon,
            rationale=rationale,
            mutation_type=MutationType.INIT,
            generation=context.generation,
            author_agent_id=agent_id,
            parent_idea_ids=(),
        )

    def mutate(self, agent_id: str, parent: Idea, context: AgentContext, mutation_type: MutationType) -> Idea:
        template = get_template(parent.template)
        params = dict(parent.params)
        market = parent.market
        horizon = parent.horizon
        suffix = "generic mutation"

        if mutation_type == MutationType.PARAM_MUTATION:
            params = template.mutate_params(params, context.rng)
            suffix = f"perturbed parameters to {params}"
        elif mutation_type == MutationType.NEW_MARKET:
            market = self._pick_market(template, context, exclude=parent.market)
            suffix = f"re-tested the same rule on a new market: {market}"
        elif mutation_type == MutationType.NEW_HORIZON:
            horizon = self._pick_horizon(context, exclude=parent.horizon)
            suffix = f"re-tested the same rule on a new time horizon: {horizon}"
        elif mutation_type == MutationType.FEATURE_CHANGE:
            candidates = [
                cls for cls in TEMPLATE_CLASSES
                if REGISTRY[cls.name].data_kind == template.data_kind and cls.name != template.name
            ]
            if candidates:
                new_template = REGISTRY[candidates[int(context.rng.integers(0, len(candidates)))].name]
                template = new_template
                params = template.random_params(context.rng)
                suffix = f"swapped the model/feature set to '{template.name}'"
            else:
                params = template.mutate_params(params, context.rng, strength=0.5)
                suffix = f"changed features/parameters more aggressively to {params}"
        elif mutation_type == MutationType.SIMPLIFICATION:
            params = template.simplify_params(params)
            suffix = f"simplified toward fewer effective degrees of freedom: {params}"
        else:
            params = template.mutate_params(params, context.rng)

        category = self._pick_category(template, context)
        rationale = f"Descendant of {parent.id} ({parent.template}): {suffix}."
        return Idea(
            id=new_idea_id(),
            template=template.name,
            category=category,
            params=params,
            market=market,
            horizon=horizon,
            rationale=rationale,
            mutation_type=mutation_type,
            generation=context.generation,
            author_agent_id=agent_id,
            parent_idea_ids=(parent.id,),
        )

    def crossover(self, agent_id: str, idea_a: Idea, idea_b: Idea, context: AgentContext) -> Idea:
        template = get_template(idea_a.template)
        if idea_b.template == idea_a.template:
            params = {}
            for name, (_low, _high, kind) in template.param_schema.items():
                if name in idea_a.params and name in idea_b.params:
                    avg = (idea_a.params[name] + idea_b.params[name]) / 2.0
                    params[name] = int(round(avg)) if kind == "int" else float(avg)
                elif name in idea_a.params:
                    params[name] = idea_a.params[name]
                elif name in idea_b.params:
                    params[name] = idea_b.params[name]
            market = idea_a.market if context.rng.random() < 0.5 else idea_b.market
            horizon = idea_a.horizon if context.rng.random() < 0.5 else idea_b.horizon
            rationale = f"Combined {idea_a.id} and {idea_b.id} (same template '{template.name}'): averaged params to {params}."
        else:
            params = dict(idea_a.params)
            market = idea_b.market
            horizon = idea_a.horizon
            rationale = (
                f"Combined {idea_a.id} ('{idea_a.template}') with {idea_b.id} ('{idea_b.template}'): "
                f"kept {template.name}'s rule but adopted the market from the other successful agent's idea."
            )
        category = self._pick_category(template, context)
        return Idea(
            id=new_idea_id(),
            template=template.name,
            category=category,
            params=params,
            market=market,
            horizon=horizon,
            rationale=rationale,
            mutation_type=MutationType.CROSSOVER,
            generation=context.generation,
            author_agent_id=agent_id,
            parent_idea_ids=(idea_a.id, idea_b.id),
        )

    @staticmethod
    def _pick_template(context: AgentContext) -> StrategyTemplate:
        names = list(REGISTRY.keys())
        return REGISTRY[names[int(context.rng.integers(0, len(names)))]]

    @staticmethod
    def _pick_category(template: StrategyTemplate, context: AgentContext):
        cats = template.categories
        return cats[int(context.rng.integers(0, len(cats)))]

    @staticmethod
    def _pick_market(template: StrategyTemplate, context: AgentContext, exclude: Optional[str] = None) -> str:
        catalog = _market_catalog_for(template)
        options = [m for m in catalog if m != exclude] or list(catalog)
        return options[int(context.rng.integers(0, len(options)))]

    @staticmethod
    def _pick_horizon(context: AgentContext, exclude: Optional[str] = None) -> str:
        options = [h for h in context.horizon_catalog if h != exclude] or list(context.horizon_catalog)
        return options[int(context.rng.integers(0, len(options)))]
