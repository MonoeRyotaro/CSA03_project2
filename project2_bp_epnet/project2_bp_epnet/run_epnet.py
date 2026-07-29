
"""
Run repeated EPNet experiments.

Quick tests:
    python run_epnet.py --dataset breast_cancer --runs 1 --generations 10
    python run_epnet.py --dataset diabetes --runs 1 --generations 10

Main experiment:
    python run_epnet.py --dataset all --runs 10 --generations 100
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.datasets import load_dataset
from src.epnet import default_config_for_dataset, evolve_network


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["breast_cancer", "diabetes", "all"],
        default="all",
    )
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--population-size", type=int, default=20)
    parser.add_argument("--initial-training-epochs", type=int, default=100)
    parser.add_argument("--partial-training-epochs", type=int, default=30)
    parser.add_argument("--final-training-epochs", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--seed-start", type=int, default=0)
    return parser.parse_args()


def run_dataset(name: str, arguments: argparse.Namespace) -> None:
    dataset = load_dataset(name, data_dir="data")
    runs: list[dict[str, float | int | str]] = []
    history: list[dict[str, float | int | str]] = []

    for run_index in range(arguments.runs):
        seed = arguments.seed_start + run_index
        config = default_config_for_dataset(name, seed=seed)
        config.generations = arguments.generations
        config.population_size = arguments.population_size
        config.initial_training_epochs = arguments.initial_training_epochs
        config.partial_training_epochs = arguments.partial_training_epochs
        config.final_training_epochs = arguments.final_training_epochs
        config.learning_rate = arguments.learning_rate

        result = evolve_network(dataset, config)
        best = result.best_individual

        runs.append(
            {
                "dataset": name,
                "method": "epnet_coursework",
                "run": run_index + 1,
                "seed": seed,
                "generations": arguments.generations,
                "population_size": arguments.population_size,
                "best_generation": result.best_generation,
                "test_loss": result.test_loss,
                "test_accuracy": result.test_accuracy,
                "hidden_nodes": best.active_hidden_nodes,
                "connections": best.active_connections,
                "training_seconds": result.training_seconds,
            }
        )

        for row in result.history:
            history.append(
                {
                    "dataset": name,
                    "method": "epnet_coursework",
                    "run": run_index + 1,
                    "seed": seed,
                    **row,
                }
            )

        print(
            f"{name} | run {run_index + 1}/{arguments.runs} | "
            f"test accuracy = {result.test_accuracy:.4f} | "
            f"hidden nodes = {best.active_hidden_nodes} | "
            f"connections = {best.active_connections}"
        )

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    runs_df = pd.DataFrame(runs)
    history_df = pd.DataFrame(history)
    summary_df = pd.DataFrame(
        [
            {
                "dataset": name,
                "method": "epnet_coursework",
                "runs": len(runs_df),
                "mean_test_accuracy": runs_df["test_accuracy"].mean(),
                "std_test_accuracy": runs_df["test_accuracy"].std(ddof=1),
                "mean_test_loss": runs_df["test_loss"].mean(),
                "mean_hidden_nodes": runs_df["hidden_nodes"].mean(),
                "mean_connections": runs_df["connections"].mean(),
                "mean_training_seconds": runs_df["training_seconds"].mean(),
            }
        ]
    )

    runs_df.to_csv(results_dir / f"{name}_epnet_runs.csv", index=False)
    history_df.to_csv(results_dir / f"{name}_epnet_history.csv", index=False)
    summary_df.to_csv(results_dir / f"{name}_epnet_summary.csv", index=False)
    print(summary_df.to_string(index=False))


def main() -> None:
    arguments = parse_arguments()
    if arguments.runs <= 0:
        raise ValueError("--runs must be positive.")
    if arguments.generations <= 0:
        raise ValueError("--generations must be positive.")

    names = (
        ["breast_cancer", "diabetes"]
        if arguments.dataset == "all"
        else [arguments.dataset]
    )
    for name in names:
        run_dataset(name, arguments)


if __name__ == "__main__":
    main()
