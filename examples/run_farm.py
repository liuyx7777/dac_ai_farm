"""Minimal programmatic example -- equivalent to:
    python -m ai_farm.cli --population 12 --generations 6 --seed 7
"""
from ai_farm.config import FarmConfig
from ai_farm.manager import ManagerAgent


def main():
    config = FarmConfig(population_size=12, num_generations=6, seed=7)
    manager = ManagerAgent(config)

    for _ in range(config.num_generations):
        report = manager.run_generation()
        print(report.render())

    print(manager.final_summary())

    print("\nTop ideas still in shared memory's public history:")
    for entry in sorted(manager.shared_memory.public_history(), key=lambda e: e["composite_score"], reverse=True)[:5]:
        print(f"  {entry}")


if __name__ == "__main__":
    main()
