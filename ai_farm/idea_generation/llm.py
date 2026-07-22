"""Optional Claude-backed idea generator.

Only used when ANTHROPIC_API_KEY is set (see idea_generation/hybrid.py for
the fallback logic). Even here, the model is NOT allowed to emit arbitrary
code: it must choose one of the vetted StrategyTemplate names and parameters
within that template's schema, which the parser validates and clips before
constructing an Idea. This keeps every LLM-sourced idea just as testable,
bounded, and safe to backtest as an algorithmically-generated one.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Optional

from ..context import AgentContext
from ..models import Idea, IdeaCategory, MutationType, new_idea_id
from ..strategies import REGISTRY, get_template
from .base import IdeaGenerator

DEFAULT_MODEL = os.environ.get("AI_FARM_LLM_MODEL", "claude-sonnet-5")

_SYSTEM_PROMPT = """You are a Money-Making Agent in an AI trading-idea research farm.
Your sole objective: propose a lawful, testable, implementable idea that could increase
a trading platform's net profit. You do not execute trades and never will -- you only
propose a strategy specification that a separate evaluation system will backtest.
You must respond with ONLY a single JSON object, no prose, no markdown fences."""


def _build_template_menu() -> str:
    lines = []
    for name, template in sorted(REGISTRY.items()):
        schema = {k: {"low": v[0], "high": v[1], "type": v[2]} for k, v in template.param_schema.items()}
        cats = [c.value for c in template.categories]
        lines.append(f"- {name}: categories={cats}, param_schema={schema}")
    return "\n".join(lines)


def _extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"LLM response did not contain a JSON object: {text[:200]!r}")
    return json.loads(match.group(0))


def _validate_and_build(
    payload: Dict[str, Any],
    agent_id: str,
    context: AgentContext,
    mutation_type: MutationType,
    parent_idea_ids: tuple,
) -> Idea:
    template_name = payload["template"]
    template = get_template(template_name)  # raises KeyError if the model invented a template name

    raw_params = payload.get("params", {})
    params = {}
    for name, (low, high, kind) in template.param_schema.items():
        val = raw_params.get(name, (low + high) / 2)
        val = min(max(float(val), low), high)
        params[name] = int(round(val)) if kind == "int" else float(val)

    category_raw = payload.get("category", template.categories[0].value)
    try:
        category = IdeaCategory(category_raw)
    except ValueError:
        category = template.categories[0]

    market = str(payload.get("market") or context.market_catalog[0])
    horizon = str(payload.get("horizon") or context.horizon_catalog[0])
    if horizon not in context.horizon_catalog:
        horizon = context.horizon_catalog[0]

    rationale = str(payload.get("rationale", "")).strip() or "LLM-proposed idea (no rationale given)."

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
        parent_idea_ids=parent_idea_ids,
    )


class LLMIdeaGenerator(IdeaGenerator):
    def __init__(self, model: Optional[str] = None):
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "LLMIdeaGenerator requires the optional 'anthropic' package. "
                "Install it with: pip install anthropic"
            ) from exc
        self._client = anthropic.Anthropic()
        self._model = model or DEFAULT_MODEL

    def _call(self, user_prompt: str) -> Dict[str, Any]:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=800,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
        return _extract_json(text)

    def propose(self, agent_id: str, context: AgentContext) -> Idea:
        history_digest = json.dumps(list(context.history[-8:]))
        prompt = f"""Available strategy templates:
{_build_template_menu()}

Available markets (regular): {list(context.market_catalog)}
Available relative-value/pair markets: {list(context.pair_market_catalog)}
Available volatility-carry markets: {list(context.vol_market_catalog)}
Available horizons: {list(context.horizon_catalog)}

Recent farm history (idea summaries, for inspiration -- do not just copy one): {history_digest}

Propose ONE brand-new idea. Respond with JSON:
{{"template": "<one of the template names>", "params": {{...within that template's schema...}},
  "market": "<pick from the matching market catalog for that template's data kind>",
  "horizon": "<one of the horizons>", "category": "<one idea category>", "rationale": "<1-3 sentences>"}}"""
        payload = self._call(prompt)
        return _validate_and_build(payload, agent_id, context, MutationType.INIT, ())

    def mutate(self, agent_id: str, parent: Idea, context: AgentContext, mutation_type: MutationType) -> Idea:
        prompt = f"""Parent idea: {json.dumps({
            "template": parent.template, "params": parent.params,
            "market": parent.market, "horizon": parent.horizon, "rationale": parent.rationale,
        })}
Template schema for '{parent.template}': {get_template(parent.template).param_schema}
Available markets/horizons: markets(regular)={list(context.market_catalog)}, pairs={list(context.pair_market_catalog)},
vol_carry={list(context.vol_market_catalog)}, horizons={list(context.horizon_catalog)}

Produce ONE mutated descendant idea using this specific mutation type: '{mutation_type.value}'.
- mutation_of_idea: tweak parameters within schema bounds.
- tested_in_another_market: keep the template/params, change the market.
- tested_in_another_time_horizon: keep the template/params, change the horizon.
- changed_features_models_or_parameters: consider switching to a related template or a substantially different parameterization.
- simplified_idea: move parameters toward simpler/more central values (fewer effective degrees of freedom).

Respond with JSON in the same schema as before (template, params, market, horizon, category, rationale explaining the mutation)."""
        payload = self._call(prompt)
        return _validate_and_build(payload, agent_id, context, mutation_type, (parent.id,))

    def crossover(self, agent_id: str, idea_a: Idea, idea_b: Idea, context: AgentContext) -> Idea:
        prompt = f"""Two successful parent ideas to combine:
A: {json.dumps({"template": idea_a.template, "params": idea_a.params, "market": idea_a.market, "horizon": idea_a.horizon})}
B: {json.dumps({"template": idea_b.template, "params": idea_b.params, "market": idea_b.market, "horizon": idea_b.horizon})}

Propose ONE combined idea that meaningfully blends elements of both (e.g. one template's rule with the
other's market/horizon, or averaged/blended parameters if they share a template). Respond with JSON in the
same schema as before (template, params, market, horizon, category, rationale explaining the combination)."""
        payload = self._call(prompt)
        return _validate_and_build(payload, agent_id, context, MutationType.CROSSOVER, (idea_a.id, idea_b.id))
