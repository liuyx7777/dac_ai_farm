from ai_farm.config import FarmConfig
from ai_farm.manager import ManagerAgent


def test_manager_runs_multiple_generations_without_crashing():
    config = FarmConfig(population_size=6, num_generations=4, seed=11, idea_engine="algorithmic")
    manager = ManagerAgent(config)
    floors = []
    for _ in range(config.num_generations):
        report = manager.run_generation()
        assert report.population_size == config.population_size
        assert len(manager.population) == config.population_size
        floors.append(manager.survival_bar.current.floor)

    assert floors == sorted(floors)  # the bar's floor never decreases
    assert len(manager.shared_memory) == config.population_size * config.num_generations


def test_every_result_pass_or_fail_lands_in_shared_memory():
    config = FarmConfig(population_size=5, num_generations=1, seed=2, idea_engine="algorithmic")
    manager = ManagerAgent(config)
    report = manager.run_generation()
    history = manager.shared_memory.public_history()
    assert len(history) == config.population_size
    assert report.num_survivors + report.num_deaths == config.population_size


def test_agents_hold_no_reference_to_manager_only_collaborators():
    config = FarmConfig(population_size=3, num_generations=1, seed=3, idea_engine="algorithmic")
    manager = ManagerAgent(config)
    manager.run_generation()
    for agent in manager.population:
        for attr_name, value in vars(agent).items():
            assert not hasattr(value, "commit"), f"{attr_name} exposes SharedMemory.commit to an agent"
            assert not hasattr(value, "submit"), f"{attr_name} exposes PlatformHandoff.submit to an agent"
            assert not hasattr(value, "allocate"), f"{attr_name} exposes ResourceAllocator.allocate to an agent"
