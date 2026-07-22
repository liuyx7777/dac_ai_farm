"""Farm-wide configuration. Every tunable knob for a run lives here so that a
run is reproducible from a single object (plus --seed)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional


@dataclass
class ScoreWeights:
    """Weights for the composite survival score. Must sum to ~1.0.

    These map directly onto the survival-score criteria in the spec:
    expected net profit, out-of-sample performance, risk-adjusted return,
    realistic transaction costs, stability across periods, reproducibility,
    novelty, and portfolio contribution.
    """

    net_profit: float = 0.20
    out_of_sample: float = 0.15
    risk_adjusted: float = 0.20
    cost_efficiency: float = 0.10
    stability: float = 0.10
    reproducibility: float = 0.10
    novelty: float = 0.075
    portfolio_contribution: float = 0.075


@dataclass
class FarmConfig:
    # Population / generations
    population_size: int = 12
    num_generations: int = 6
    seed: int = 7

    # Idea generation
    idea_engine: str = "hybrid"  # "hybrid" | "algorithmic" | "llm"

    # Compute / reproduction
    base_compute_budget: int = 2
    elite_fraction: float = 0.3
    elite_compute_multiplier: int = 3
    crossover_rate: float = 0.35
    immigrant_fraction: float = 0.2  # fraction of refill slots that are fresh random agents

    # Survival bar
    initial_bar_floor: float = 0.35
    survival_percentile: float = 40.0
    bar_ratchet_every: int = 3
    bar_ratchet_amount: float = 0.03
    bar_stress_every: int = 5
    bar_stress_bonus: float = 0.12

    # Evaluation
    score_weights: ScoreWeights = field(default_factory=ScoreWeights)
    commission_bps: float = 1.0
    slippage_bps: float = 2.0
    train_test_split: float = 0.6
    reproducibility_trials: int = 5
    platform_submission_threshold: float = 0.55

    # Data / persistence
    memory_path: Optional[Path] = None

    def __post_init__(self):
        if isinstance(self.memory_path, str):
            self.memory_path = Path(self.memory_path)
