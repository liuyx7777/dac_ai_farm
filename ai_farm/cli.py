from __future__ import annotations

import argparse
from pathlib import Path

from .config import FarmConfig
from .manager import ManagerAgent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ai-farm", description="Run the AI Farm: a population of Money-Making Agents.")
    parser.add_argument("--population", type=int, default=12, help="agents per generation")
    parser.add_argument("--generations", type=int, default=6, help="number of generations to run")
    parser.add_argument("--seed", type=int, default=7, help="RNG seed for reproducibility")
    parser.add_argument(
        "--idea-engine", choices=["hybrid", "algorithmic", "llm"], default="hybrid",
        help="'hybrid' uses Claude when ANTHROPIC_API_KEY is set and falls back to algorithmic otherwise",
    )
    parser.add_argument("--memory-path", type=str, default=None, help="optional path to write a JSONL log of every idea/result")
    parser.add_argument("--quiet", action="store_true", help="only print the final summary")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    config = FarmConfig(
        population_size=args.population,
        num_generations=args.generations,
        seed=args.seed,
        idea_engine=args.idea_engine,
        memory_path=Path(args.memory_path) if args.memory_path else None,
    )
    manager = ManagerAgent(config)
    for _ in range(config.num_generations):
        report = manager.run_generation()
        if not args.quiet:
            print(report.render())
    print(manager.final_summary())


if __name__ == "__main__":
    main()
