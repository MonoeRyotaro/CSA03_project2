"""
Download the two benchmark datasets and save inspectable CSV copies.

Run:
    python download_data.py

No dataset file is bundled in this project. This script retrieves:
- UCI Breast Cancer Wisconsin (Original), dataset ID 15;
- OpenML Pima Indians Diabetes, dataset ID 37.
"""

from src.datasets import load_dataset


def main() -> None:
    breast = load_dataset("breast_cancer", data_dir="data")
    diabetes = load_dataset("diabetes", data_dir="data")

    print(
        "Breast Cancer:",
        breast.x_train.shape,
        breast.x_validation.shape,
        breast.x_test.shape,
    )
    print(
        "Diabetes:",
        diabetes.x_train.shape,
        diabetes.x_validation.shape,
        diabetes.x_test.shape,
    )
    print("Raw downloaded copies were saved in the data directory.")


if __name__ == "__main__":
    main()
