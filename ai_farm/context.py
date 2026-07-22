"""AgentContext: the ONLY object a Money-Making Agent ever receives.

It deliberately carries no reference to the SurvivalBar, the Evaluator/
ScoreCard writer, SharedMemory.commit, the ResourceAllocator, or the
PlatformHandoff -- an agent has no path to reach any manager-only operation
starting from this object. ``history`` is a read-only tuple of plain-dict
summaries (see memory.shared_memory.SharedMemory.public_history) an agent may
consult for inspiration; it contains no ability to mutate the underlying
records.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class AgentContext:
    generation: int
    market_catalog: Tuple[str, ...]
    pair_market_catalog: Tuple[str, ...]
    vol_market_catalog: Tuple[str, ...]
    horizon_catalog: Tuple[str, ...]
    regimes: Tuple[str, ...]
    history: Tuple[dict, ...]
    rng: np.random.Generator
