from __future__ import annotations

from typing import Dict, List, Type

from .base import StrategyTemplate
from .templates import (
    MeanReversionTemplate,
    MomentumTemplate,
    PairsRelativeValueTemplate,
    VolatilityBreakoutTemplate,
    VolRiskPremiumTemplate,
    VolTargetAllocationTemplate,
)

TEMPLATE_CLASSES: List[Type[StrategyTemplate]] = [
    MomentumTemplate,
    MeanReversionTemplate,
    VolatilityBreakoutTemplate,
    PairsRelativeValueTemplate,
    VolTargetAllocationTemplate,
    VolRiskPremiumTemplate,
]

REGISTRY: Dict[str, StrategyTemplate] = {cls.name: cls() for cls in TEMPLATE_CLASSES}


def get_template(name: str) -> StrategyTemplate:
    try:
        return REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"Unknown strategy template {name!r}. Known: {sorted(REGISTRY)}") from exc


def template_names() -> List[str]:
    return sorted(REGISTRY)


__all__ = ["StrategyTemplate", "REGISTRY", "get_template", "template_names", "TEMPLATE_CLASSES"]
