from ai_farm.evaluation.survival import SurvivalBar
from ai_farm.permissions import Role


def test_bar_floor_never_decreases_even_after_a_weak_generation():
    bar = SurvivalBar(initial_floor=0.3, percentile=40, ratchet_every=100, ratchet_amount=0.05, stress_every=0)
    strong = bar.update([0.6, 0.7, 0.8], generation=1, caller=Role.MANAGER)
    assert strong.floor > 0.3
    weak = bar.update([0.01, 0.02], generation=2, caller=Role.MANAGER)
    assert weak.floor >= strong.floor


def test_bar_ratchets_up_periodically_regardless_of_scores():
    bar = SurvivalBar(initial_floor=0.2, percentile=10, ratchet_every=2, ratchet_amount=0.05, stress_every=0)
    bar.update([0.05], generation=1, caller=Role.MANAGER)
    second = bar.update([0.05], generation=2, caller=Role.MANAGER)
    assert second.floor >= 0.25 - 1e-9


def test_stress_generation_raises_the_effective_threshold():
    bar = SurvivalBar(initial_floor=0.2, percentile=10, ratchet_every=1000, ratchet_amount=0.0, stress_every=2, stress_bonus=0.2)
    scores = [0.3, 0.32, 0.34, 0.36, 0.38]
    normal = bar.update(scores, generation=1, caller=Role.MANAGER)
    stress = bar.update(scores, generation=2, caller=Role.MANAGER)
    assert stress.is_stress_generation
    assert not normal.is_stress_generation
    assert stress.effective_threshold > normal.effective_threshold
