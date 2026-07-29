"""
Run repeated fixed-neural-network experiments.

Examples:
    python run_bp.py --dataset breast_cancer --runs 10
    python run_bp.py --dataset diabetes --runs 10
    python run_bp.py --dataset all --runs 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.datasets import load_dataset
from src.fixed_network import train_fixed_network


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=["breast_cancer", "diabetes", "all"],
        default="all",
    )
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--hidden-size", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=0)
    return parser.parse_args()


def run_dataset(name: str, arguments: argparse.Namespace) -> None:
    data = load_dataset(name, data_dir="data")
    result_rows: list[dict[str, float | int | str]] = []
    history_rows: list[dict[str, float | int | str]] = []

    for run_index in range(arguments.runs):
        seed = arguments.seed_start + run_index
        result = train_fixed_network(
            dataset=data,
            hidden_size=arguments.hidden_size,
            epochs=arguments.epochs,
            learning_rate=arguments.learning_rate,
            patience=arguments.patience,
            seed=seed,
        )

        result_rows.append(
            {
                "dataset": name,
                "method": "fixed_nn_bp",
                "run": run_index + 1,
                "seed": seed,
                "hidden_size": arguments.hidden_size,
                "best_epoch": result.best_epoch,
                "test_loss": result.test_loss,
                "test_accuracy": result.test_accuracy,
                "training_seconds": result.training_seconds,
            }
        )

        for row in result.history:
            history_rows.append(
                {
                    "dataset": name,
                    "method": "fixed_nn_bp",
                    "run": run_index + 1,
                    "seed": seed,
                    **row,
                }
            )

        print(
            f"{name} | run {run_index + 1}/{arguments.runs} | "
            f"test accuracy = {result.test_accuracy:.4f}"
        )

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    runs_df = pd.DataFrame(result_rows)
    history_df = pd.DataFrame(history_rows)
    summary_df = pd.DataFrame(
        [
            {
                "dataset": name,
                "method": "fixed_nn_bp",
                "runs": len(runs_df),
                "mean_test_accuracy": runs_df["test_accuracy"].mean(),
                "std_test_accuracy": runs_df["test_accuracy"].std(ddof=1),
                "mean_test_loss": runs_df["test_loss"].mean(),
                "mean_training_seconds": runs_df["training_seconds"].mean(),
            }
        ]
    )

    runs_df.to_csv(results_dir / f"{name}_bp_runs.csv", index=False)
    history_df.to_csv(results_dir / f"{name}_bp_history.csv", index=False)
    summary_df.to_csv(results_dir / f"{name}_bp_summary.csv", index=False)

    print(summary_df.to_string(index=False))


def main() -> None:
    arguments = parse_arguments()
    if arguments.runs <= 0:
        raise ValueError("--runs must be positive.")

    names = (
        ["breast_cancer", "diabetes"]
        if arguments.dataset == "all"
        else [arguments.dataset]
    )
    for name in names:
        run_dataset(name, arguments)


if __name__ == "__main__":
    main()
