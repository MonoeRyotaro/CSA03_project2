"""
Fixed feed-forward neural network trained by backpropagation.

The training-loop structure follows the official PyTorch optimization tutorial:
https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html

Relevant pattern:
    optimizer.zero_grad()
    prediction = model(x)
    loss = loss_function(prediction, y)
    loss.backward()
    optimizer.step()

Changes for this project:
- full-batch learning for the small benchmark datasets;
- one fixed hidden layer with sigmoid activation;
- validation-based checkpoint selection;
- history recording for later comparison with EPNet.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import random
import time

import numpy as np
import torch
from torch import nn

from .datasets import DatasetSplit


class FixedNeuralNetwork(nn.Module):
    """One-hidden-layer network whose architecture remains fixed."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        number_of_classes: int,
    ) -> None:
        super().__init__()
        self.hidden = nn.Linear(input_size, hidden_size)
        self.activation = nn.Sigmoid()
        self.output = nn.Linear(hidden_size, number_of_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden_values = self.activation(self.hidden(x))
        return self.output(hidden_values)


@dataclass
class TrainingResult:
    model: FixedNeuralNetwork
    best_epoch: int
    training_seconds: float
    history: list[dict[str, float]]
    test_loss: float
    test_accuracy: float


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _to_tensor(array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    return torch.as_tensor(array, dtype=dtype)


def _evaluate(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_function: nn.Module,
) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = loss_function(logits, y).item()
        predictions = torch.argmax(logits, dim=1)
        accuracy = (predictions == y).float().mean().item()
    return loss, accuracy


def train_fixed_network(
    dataset: DatasetSplit,
    hidden_size: int = 10,
    epochs: int = 1000,
    learning_rate: float = 0.1,
    patience: int = 100,
    seed: int = 0,
) -> TrainingResult:
    """Train a fixed network using standard gradient backpropagation."""
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if patience <= 0:
        raise ValueError("patience must be positive.")

    set_random_seed(seed)

    x_train = _to_tensor(dataset.x_train, torch.float32)
    y_train = _to_tensor(dataset.y_train, torch.long)
    x_validation = _to_tensor(dataset.x_validation, torch.float32)
    y_validation = _to_tensor(dataset.y_validation, torch.long)
    x_test = _to_tensor(dataset.x_test, torch.float32)
    y_test = _to_tensor(dataset.y_test, torch.long)

    model = FixedNeuralNetwork(
        input_size=dataset.input_size,
        hidden_size=hidden_size,
        number_of_classes=dataset.number_of_classes,
    )

    # CrossEntropyLoss applies log-softmax internally, so forward() returns logits.
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    best_validation_loss = float("inf")
    best_epoch = 0
    best_state = deepcopy(model.state_dict())
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []

    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()

        optimizer.zero_grad()
        logits = model(x_train)
        training_loss = loss_function(logits, y_train)
        training_loss.backward()
        optimizer.step()

        validation_loss, validation_accuracy = _evaluate(
            model, x_validation, y_validation, loss_function
        )
        training_accuracy = (
            torch.argmax(logits.detach(), dim=1) == y_train
        ).float().mean().item()

        history.append(
            {
                "epoch": float(epoch),
                "training_loss": float(training_loss.item()),
                "training_accuracy": training_accuracy,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
            }
        )

        if validation_loss < best_validation_loss - 1e-10:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    training_seconds = time.perf_counter() - start_time
    model.load_state_dict(best_state)

    test_loss, test_accuracy = _evaluate(
        model, x_test, y_test, loss_function
    )

    return TrainingResult(
        model=model,
        best_epoch=best_epoch,
        training_seconds=training_seconds,
        history=history,
        test_loss=test_loss,
        test_accuracy=test_accuracy,
    )
