"""
Dataset download, cleaning, and paper-compatible splitting.

Sources
-------
1. Breast Cancer Wisconsin (Original), UCI dataset ID 15:
   https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original

   Retrieval pattern adapted from the official UCI example:
       from ucimlrepo import fetch_ucirepo
       dataset = fetch_ucirepo(id=15)

2. Pima Indians Diabetes, OpenML dataset ID 37:
   https://www.openml.org/d/37

   Retrieval uses scikit-learn's official fetch_openml API:
       fetch_openml(data_id=37, as_frame=True)

3. Dataset partitions follow Yao and Liu (1997), p. 703:
   Breast Cancer: 349 train, 175 validation, 175 test.
   Diabetes:      384 train, 192 validation, 192 test.

The original row order is preserved. Missing-value imputation and scaling are
fitted only on the training set to avoid information leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from ucimlrepo import fetch_ucirepo


DatasetName = Literal["breast_cancer", "diabetes"]


@dataclass
class DatasetSplit:
    x_train: np.ndarray
    y_train: np.ndarray
    x_validation: np.ndarray
    y_validation: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    input_size: int
    number_of_classes: int
    class_names: list[str]


def _save_raw_copy(features: pd.DataFrame, target: pd.Series, path: Path) -> None:
    """Save a local copy so the exact downloaded rows can be inspected."""
    path.parent.mkdir(parents=True, exist_ok=True)
    combined = features.copy()
    combined["target"] = target.to_numpy()
    combined.to_csv(path, index=False)


def _prepare_arrays(
    features: pd.DataFrame,
    target: pd.Series,
    train_end: int,
    validation_end: int,
) -> DatasetSplit:
    """Split first, then fit preprocessing only on the training rows."""
    if len(features) < validation_end:
        raise ValueError(
            f"Expected at least {validation_end} rows, but received {len(features)}."
        )

    x_train_df = features.iloc[:train_end].copy()
    x_validation_df = features.iloc[train_end:validation_end].copy()
    x_test_df = features.iloc[validation_end:].copy()

    y_train = target.iloc[:train_end].to_numpy(dtype=np.int64)
    y_validation = target.iloc[train_end:validation_end].to_numpy(dtype=np.int64)
    y_test = target.iloc[validation_end:].to_numpy(dtype=np.int64)

    # Missing values exist in the original breast-cancer data.
    # The median is estimated from the training set only.
    imputer = SimpleImputer(strategy="median")
    x_train = imputer.fit_transform(x_train_df)
    x_validation = imputer.transform(x_validation_df)
    x_test = imputer.transform(x_test_df)

    # Yao and Liu explicitly rescaled the diabetes inputs to [0, 1].
    # We apply the same fixed preprocessing procedure to both datasets so that
    # BP and the future EPNet implementation receive identical input arrays.
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_validation = scaler.transform(x_validation).astype(np.float32)
    x_test = scaler.transform(x_test).astype(np.float32)

    number_of_classes = int(np.max(target.to_numpy())) + 1
    return DatasetSplit(
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        x_test=x_test,
        y_test=y_test,
        input_size=x_train.shape[1],
        number_of_classes=number_of_classes,
        class_names=[],
    )


def load_breast_cancer(data_dir: str | Path = "data") -> DatasetSplit:
    """Download UCI Breast Cancer Wisconsin (Original), ID 15."""
    dataset = fetch_ucirepo(id=15)
    features = dataset.data.features.copy()
    target_df = dataset.data.targets.copy()

    if len(features) != 699 or features.shape[1] != 9:
        raise ValueError(
            "Unexpected Breast Cancer dataset shape. "
            f"Expected (699, 9), received {features.shape}."
        )

    # UCI class values are 2 (benign) and 4 (malignant).
    raw_target = pd.to_numeric(target_df.iloc[:, 0], errors="raise")
    mapping = {2: 0, 4: 1}
    target = raw_target.map(mapping)
    if target.isna().any():
        raise ValueError("Unexpected class labels in the breast-cancer dataset.")
    target = target.astype(np.int64)

    _save_raw_copy(
        features,
        target,
        Path(data_dir) / "breast_cancer_uci15.csv",
    )

    split = _prepare_arrays(
        features=features,
        target=target,
        train_end=349,
        validation_end=524,
    )
    split.class_names = ["benign", "malignant"]
    return split


def load_diabetes(data_dir: str | Path = "data") -> DatasetSplit:
    """Download Pima Indians Diabetes from OpenML, dataset ID 37."""
    dataset = fetch_openml(data_id=37, as_frame=True, parser="auto")
    features = dataset.data.copy()
    raw_target = dataset.target.copy()

    if len(features) != 768 or features.shape[1] != 8:
        raise ValueError(
            "Unexpected Pima Diabetes dataset shape. "
            f"Expected (768, 8), received {features.shape}."
        )

    # OpenML commonly stores the labels as tested_negative/tested_positive.
    normalized = raw_target.astype(str).str.strip().str.lower()
    label_mapping = {
        "tested_negative": 0,
        "negative": 0,
        "0": 0,
        "tested_positive": 1,
        "positive": 1,
        "1": 1,
    }
    target = normalized.map(label_mapping)
    if target.isna().any():
        labels = sorted(normalized.unique().tolist())
        raise ValueError(f"Unexpected diabetes class labels: {labels}")
    target = target.astype(np.int64)

    _save_raw_copy(
        features,
        target,
        Path(data_dir) / "pima_diabetes_openml37.csv",
    )

    split = _prepare_arrays(
        features=features,
        target=target,
        train_end=384,
        validation_end=576,
    )
    split.class_names = ["tested_negative", "tested_positive"]
    return split


def load_dataset(
    name: DatasetName,
    data_dir: str | Path = "data",
) -> DatasetSplit:
    if name == "breast_cancer":
        return load_breast_cancer(data_dir)
    if name == "diabetes":
        return load_diabetes(data_dir)
    raise ValueError(f"Unsupported dataset: {name}")
