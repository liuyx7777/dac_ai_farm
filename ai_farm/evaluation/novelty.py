"""Novelty scoring: how different is this idea from the platform's existing
strategy library and from everything the farm has already tried?

Pure read-only comparison logic -- no privileged access needed, but in
practice this is only ever invoked from Evaluator (manager-side)."""
from __future__ import annotations

from typing import Any, Dict, Iterable

from ..strategies import get_template


def _param_similarity(template_name: str, params_a: Dict[str, Any], params_b: Dict[str, Any]) -> float:
    template = get_template(template_name)
    diffs = []
    for name, (low, high, _kind) in template.param_schema.items():
        if name in params_a and name in params_b:
            span = max(high - low, 1e-9)
            diffs.append(abs(params_a[name] - params_b[name]) / span)
    if not diffs:
        return 0.0
    return max(0.0, 1.0 - (sum(diffs) / len(diffs)))


def idea_similarity(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    """Both ``a`` and ``b`` are dicts with keys: template, category, market,
    horizon, params."""
    template_sim = 1.0 if a["template"] == b["template"] else 0.0
    category_sim = 1.0 if a["category"] == b["category"] else 0.0
    market_sim = 1.0 if a["market"] == b["market"] else 0.0
    horizon_sim = 1.0 if a["horizon"] == b["horizon"] else 0.0
    param_sim = _param_similarity(a["template"], a["params"], b["params"]) if template_sim else 0.0

    return 0.35 * template_sim + 0.15 * category_sim + 0.15 * market_sim + 0.10 * horizon_sim + 0.25 * param_sim


def novelty_score(candidate: Dict[str, Any], references: Iterable[Dict[str, Any]]) -> float:
    max_sim = 0.0
    for ref in references:
        sim = idea_similarity(candidate, ref)
        if sim > max_sim:
            max_sim = sim
        if max_sim >= 0.999:
            break
    return max(0.0, 1.0 - max_sim)
