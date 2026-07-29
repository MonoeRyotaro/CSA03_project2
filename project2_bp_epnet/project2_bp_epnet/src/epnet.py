
"""
A practical EPNet implementation for Project 2.

Algorithm source:
Xin Yao and Yong Liu, "A New Evolutionary System for Evolving Artificial
Neural Networks," IEEE Transactions on Neural Networks, 8(3), 694-713, 1997.

Implemented paper components:
- simultaneous storage of weights and architecture masks;
- population of feed-forward sigmoid networks;
- partial BP training;
- validation-set fitness;
- rank-based parent selection;
- sequential mutation preference:
  hidden-node deletion -> connection deletion ->
  connection addition -> hidden-node addition;
- replacement of the worst individual by an accepted offspring;
- preference for compact networks.

Important limitation:
This is a coursework-oriented reimplementation, not the authors' original
source code. The paper did not publish source code. The simulated-annealing
stage and the paper's nonconvergent connection-significance test are replaced
by simpler, documented approximations. See SOURCES.md and README.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
import math
import random
import time
from typing import Callable

import numpy as np
import torch
from torch import nn

from .datasets import DatasetSplit


@dataclass
class EPNetConfig:
    population_size: int = 20
    generations: int = 100
    max_hidden_nodes: int = 12
    initial_hidden_min: int = 1
    initial_hidden_max: int = 3
    initial_connection_density: float = 1.0
    initial_training_epochs: int = 100
    partial_training_epochs: int = 30
    final_training_epochs: int = 200
    learning_rate: float = 0.1
    max_deleted_connections: int = 3
    max_added_connections: int = 3
    weight_mutation_sigma: float = 0.05
    acceptance_tolerance: float = 1e-8
    seed: int = 0
    minimum_training_improvement: float = 1e-4


@dataclass
class Individual:
    input_hidden_weights: torch.Tensor
    hidden_biases: torch.Tensor
    hidden_output_weights: torch.Tensor
    output_biases: torch.Tensor
    hidden_mask: torch.Tensor
    input_hidden_mask: torch.Tensor
    hidden_output_mask: torch.Tensor
    validation_loss: float = float("inf")
    validation_accuracy: float = 0.0

    def clone(self) -> "Individual":
        return deepcopy(self)

    @property
    def active_hidden_nodes(self) -> int:
        return int(self.hidden_mask.sum().item())

    @property
    def active_connections(self) -> int:
        ih = self.input_hidden_mask * self.hidden_mask[:, None]
        ho = self.hidden_output_mask * self.hidden_mask[None, :]
        return int(ih.sum().item() + ho.sum().item())

    @property
    def complexity(self) -> int:
        return self.active_hidden_nodes + self.active_connections


@dataclass
class EPNetResult:
    best_individual: Individual
    best_generation: int
    test_loss: float
    test_accuracy: float
    training_seconds: float
    history: list[dict[str, float | int]] = field(default_factory=list)


class MaskedNetwork(nn.Module):
    """Differentiable view of one EPNet individual."""

    def __init__(self, individual: Individual) -> None:
        super().__init__()
        self.input_hidden_weights = nn.Parameter(
            individual.input_hidden_weights.clone()
        )
        self.hidden_biases = nn.Parameter(individual.hidden_biases.clone())
        self.hidden_output_weights = nn.Parameter(
            individual.hidden_output_weights.clone()
        )
        self.output_biases = nn.Parameter(individual.output_biases.clone())

        self.register_buffer("hidden_mask", individual.hidden_mask.clone())
        self.register_buffer(
            "input_hidden_mask", individual.input_hidden_mask.clone()
        )
        self.register_buffer(
            "hidden_output_mask", individual.hidden_output_mask.clone()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        effective_ih = (
            self.input_hidden_weights
            * self.input_hidden_mask
            * self.hidden_mask[:, None]
        )
        hidden = torch.sigmoid(
            x @ effective_ih.T + self.hidden_biases
        )
        hidden = hidden * self.hidden_mask

        effective_ho = (
            self.hidden_output_weights
            * self.hidden_output_mask
            * self.hidden_mask[None, :]
        )
        return hidden @ effective_ho.T + self.output_biases

    def export(self, template: Individual) -> Individual:
        result = template.clone()
        result.input_hidden_weights = self.input_hidden_weights.detach().clone()
        result.hidden_biases = self.hidden_biases.detach().clone()
        result.hidden_output_weights = self.hidden_output_weights.detach().clone()
        result.output_biases = self.output_biases.detach().clone()
        return result


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _tensor(array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    return torch.tensor(np.array(array, copy=True), dtype=dtype)


def _dataset_tensors(dataset: DatasetSplit) -> dict[str, torch.Tensor]:
    return {
        "x_train": _tensor(dataset.x_train, torch.float32),
        "y_train": _tensor(dataset.y_train, torch.long),
        "x_validation": _tensor(dataset.x_validation, torch.float32),
        "y_validation": _tensor(dataset.y_validation, torch.long),
        "x_test": _tensor(dataset.x_test, torch.float32),
        "y_test": _tensor(dataset.y_test, torch.long),
    }


def create_random_individual(
    input_size: int,
    output_size: int,
    config: EPNetConfig,
    generator: torch.Generator,
) -> Individual:
    hidden_count = random.randint(
        config.initial_hidden_min,
        min(config.initial_hidden_max, config.max_hidden_nodes),
    )

    hidden_mask = torch.zeros(config.max_hidden_nodes)
    chosen = random.sample(range(config.max_hidden_nodes), hidden_count)
    hidden_mask[chosen] = 1.0

    input_hidden_mask = (
        torch.rand(
            (config.max_hidden_nodes, input_size),
            generator=generator,
        )
        < config.initial_connection_density
    ).float()
    hidden_output_mask = (
        torch.rand(
            (output_size, config.max_hidden_nodes),
            generator=generator,
        )
        < config.initial_connection_density
    ).float()

    # Inactive nodes have no active connections.
    input_hidden_mask *= hidden_mask[:, None]
    hidden_output_mask *= hidden_mask[None, :]

    return Individual(
        input_hidden_weights=torch.empty(
            config.max_hidden_nodes, input_size
        ).uniform_(-0.5, 0.5, generator=generator),
        hidden_biases=torch.empty(
            config.max_hidden_nodes
        ).uniform_(-0.5, 0.5, generator=generator),
        hidden_output_weights=torch.empty(
            output_size, config.max_hidden_nodes
        ).uniform_(-0.5, 0.5, generator=generator),
        output_biases=torch.empty(output_size).uniform_(
            -0.5, 0.5, generator=generator
        ),
        hidden_mask=hidden_mask,
        input_hidden_mask=input_hidden_mask,
        hidden_output_mask=hidden_output_mask,
    )


def partial_train(
    individual: Individual,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int,
    learning_rate: float,
) -> Individual:
    """Partial BP training, following the hybrid-training idea in EPNet."""
    if epochs <= 0:
        return individual.clone()

    model = MaskedNetwork(individual)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(x_train)
        loss = loss_function(logits, y_train)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            model.input_hidden_weights *= model.input_hidden_mask
            model.hidden_output_weights *= model.hidden_output_mask

    return model.export(individual)


def evaluate(
    individual: Individual,
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[float, float]:
    model = MaskedNetwork(individual)
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y).item()
        prediction = torch.argmax(logits, dim=1)
        accuracy = (prediction == y).float().mean().item()
    return float(loss), float(accuracy)


def evaluate_validation(
    individual: Individual,
    x_validation: torch.Tensor,
    y_validation: torch.Tensor,
) -> Individual:
    result = individual.clone()
    result.validation_loss, result.validation_accuracy = evaluate(
        result, x_validation, y_validation
    )
    return result


def _rank_selection(population: list[Individual]) -> Individual:
    """
    Select by rank.

    Better individuals receive larger integer weights. This is a direct,
    readable implementation of rank-based selection; no crossover is used.
    """
    ranked = sorted(population, key=lambda item: item.validation_loss)
    n = len(ranked)
    weights = list(range(n, 0, -1))
    return random.choices(ranked, weights=weights, k=1)[0]


def _delete_hidden_node(parent: Individual) -> Individual | None:
    active = torch.where(parent.hidden_mask > 0.5)[0].tolist()
    if len(active) <= 1:
        return None

    child = parent.clone()
    node = random.choice(active)
    child.hidden_mask[node] = 0.0
    child.input_hidden_mask[node, :] = 0.0
    child.hidden_output_mask[:, node] = 0.0
    return child


def _active_connection_locations(
    individual: Individual,
) -> list[tuple[str, int, int]]:
    locations: list[tuple[str, int, int]] = []
    for h in range(individual.hidden_mask.numel()):
        if individual.hidden_mask[h] <= 0.5:
            continue
        for i in range(individual.input_hidden_mask.shape[1]):
            if individual.input_hidden_mask[h, i] > 0.5:
                locations.append(("ih", h, i))
        for o in range(individual.hidden_output_mask.shape[0]):
            if individual.hidden_output_mask[o, h] > 0.5:
                locations.append(("ho", o, h))
    return locations


def _inactive_connection_locations(
    individual: Individual,
) -> list[tuple[str, int, int]]:
    locations: list[tuple[str, int, int]] = []
    for h in range(individual.hidden_mask.numel()):
        if individual.hidden_mask[h] <= 0.5:
            continue
        for i in range(individual.input_hidden_mask.shape[1]):
            if individual.input_hidden_mask[h, i] <= 0.5:
                locations.append(("ih", h, i))
        for o in range(individual.hidden_output_mask.shape[0]):
            if individual.hidden_output_mask[o, h] <= 0.5:
                locations.append(("ho", o, h))
    return locations


def _delete_connections(
    parent: Individual,
    maximum: int,
) -> Individual | None:
    locations = _active_connection_locations(parent)
    if len(locations) <= 1:
        return None

    child = parent.clone()
    count = random.randint(1, min(maximum, len(locations) - 1))
    for kind, a, b in random.sample(locations, count):
        if kind == "ih":
            child.input_hidden_mask[a, b] = 0.0
        else:
            child.hidden_output_mask[a, b] = 0.0
    return child


def _add_connections(
    parent: Individual,
    maximum: int,
    sigma: float,
) -> Individual | None:
    locations = _inactive_connection_locations(parent)
    if not locations:
        return None

    child = parent.clone()
    count = random.randint(1, min(maximum, len(locations)))
    for kind, a, b in random.sample(locations, count):
        if kind == "ih":
            child.input_hidden_mask[a, b] = 1.0
            child.input_hidden_weights[a, b] = torch.randn(()) * sigma
        else:
            child.hidden_output_mask[a, b] = 1.0
            child.hidden_output_weights[a, b] = torch.randn(()) * sigma
    return child


def _add_hidden_node(
    parent: Individual,
    sigma: float,
) -> Individual | None:
    inactive = torch.where(parent.hidden_mask <= 0.5)[0].tolist()
    active = torch.where(parent.hidden_mask > 0.5)[0].tolist()
    if not inactive or not active:
        return None

    child = parent.clone()
    source = random.choice(active)
    new_node = random.choice(inactive)

    # Node splitting approximates the behavior-preserving operation in EPNet.
    child.hidden_mask[new_node] = 1.0
    child.input_hidden_mask[new_node, :] = child.input_hidden_mask[source, :]
    child.hidden_output_mask[:, new_node] = child.hidden_output_mask[:, source]

    child.input_hidden_weights[new_node, :] = (
        child.input_hidden_weights[source, :]
        + torch.randn_like(child.input_hidden_weights[source, :]) * sigma
    )
    child.hidden_biases[new_node] = (
        child.hidden_biases[source] + torch.randn(()) * sigma
    )

    # Split outgoing influence approximately between the two nodes.
    original_outgoing = child.hidden_output_weights[:, source].clone()
    child.hidden_output_weights[:, source] = original_outgoing * 0.5
    child.hidden_output_weights[:, new_node] = (
        original_outgoing * 0.5
        + torch.randn_like(original_outgoing) * sigma
    )
    return child


def _weight_perturbation(
    parent: Individual,
    sigma: float,
) -> Individual:
    """Small behavioral mutation used as a simple SA-like fallback."""
    child = parent.clone()
    child.input_hidden_weights += (
        torch.randn_like(child.input_hidden_weights) * sigma
    )
    child.hidden_biases += torch.randn_like(child.hidden_biases) * sigma
    child.hidden_output_weights += (
        torch.randn_like(child.hidden_output_weights) * sigma
    )
    child.output_biases += torch.randn_like(child.output_biases) * sigma
    return child


def _try_mutation(
    parent: Individual,
    mutation: Callable[[Individual], Individual | None],
    tensors: dict[str, torch.Tensor],
    config: EPNetConfig,
    worst_loss: float,
) -> Individual | None:
    child = mutation(parent)
    if child is None:
        return None

    child = partial_train(
        child,
        tensors["x_train"],
        tensors["y_train"],
        config.partial_training_epochs,
        config.learning_rate,
    )
    child = evaluate_validation(
        child,
        tensors["x_validation"],
        tensors["y_validation"],
    )

    if child.validation_loss < worst_loss - config.acceptance_tolerance:
        return child
    return None


def evolve_network(
    dataset: DatasetSplit,
    config: EPNetConfig,
) -> EPNetResult:
    set_seed(config.seed)
    tensors = _dataset_tensors(dataset)
    generator = torch.Generator().manual_seed(config.seed)
    start = time.perf_counter()

    population: list[Individual] = []
    for _ in range(config.population_size):
        individual = create_random_individual(
            dataset.input_size,
            dataset.number_of_classes,
            config,
            generator,
        )
        individual = partial_train(
            individual,
            tensors["x_train"],
            tensors["y_train"],
            config.initial_training_epochs,
            config.learning_rate,
        )
        individual = evaluate_validation(
            individual,
            tensors["x_validation"],
            tensors["y_validation"],
        )
        population.append(individual)

    history: list[dict[str, float | int]] = []
    best_seen = min(population, key=lambda item: item.validation_loss).clone()
    best_generation = 0

    for generation in range(1, config.generations + 1):
        population.sort(key=lambda item: item.validation_loss)
        parent = _rank_selection(population)
        worst_loss = population[-1].validation_loss

        # First attempt additional partial BP training.
        trained = partial_train(
            parent,
            tensors["x_train"],
            tensors["y_train"],
            config.partial_training_epochs,
            config.learning_rate,
        )
        trained = evaluate_validation(
            trained,
            tensors["x_validation"],
            tensors["y_validation"],
        )

        offspring: Individual | None = None
        mutation_name = "partial_training"

        training_improvement = (
            parent.validation_loss - trained.validation_loss
        )

        if training_improvement > config.minimum_training_improvement:
            offspring = trained
        else:
            # Simplified simulated-annealing-like weight perturbation.
            perturbed = _weight_perturbation(
                parent, config.weight_mutation_sigma
            )
            perturbed = partial_train(
                perturbed,
                tensors["x_train"],
                tensors["y_train"],
                config.partial_training_epochs,
                config.learning_rate,
            )
            perturbed = evaluate_validation(
                perturbed,
                tensors["x_validation"],
                tensors["y_validation"],
            )

            perturbation_improvement = (
                parent.validation_loss - perturbed.validation_loss
            )

            if perturbation_improvement > config.minimum_training_improvement:
                offspring = perturbed
                mutation_name = "weight_perturbation"
            else:
                mutation_sequence = [
                    (
                        "hidden_node_deletion",
                        lambda item: _delete_hidden_node(item),
                    ),
                    (
                        "connection_deletion",
                        lambda item: _delete_connections(
                            item, config.max_deleted_connections
                        ),
                    ),
                    (
                        "connection_addition",
                        lambda item: _add_connections(
                            item,
                            config.max_added_connections,
                            config.weight_mutation_sigma,
                        ),
                    ),
                    (
                        "hidden_node_addition",
                        lambda item: _add_hidden_node(
                            item, config.weight_mutation_sigma
                        ),
                    ),
                ]
                for name, mutation in mutation_sequence:
                    candidate = _try_mutation(
                        parent,
                        mutation,
                        tensors,
                        config,
                        worst_loss,
                    )
                    if candidate is not None:
                        offspring = candidate
                        mutation_name = name
                        break

        if offspring is not None:
            # Further training replaces its parent; structural offspring
            # replaces the worst. This preserves the paper's main intent.
            if mutation_name in {"partial_training", "weight_perturbation"}:
                parent_index = next(
                    (
                        i
                        for i, item in enumerate(population)
                        if item is parent
                    ),
                    None,
                )
                if parent_index is not None:
                    population[parent_index] = offspring
                else:
                    population[-1] = offspring
            else:
                population[-1] = offspring

        population.sort(key=lambda item: item.validation_loss)
        current_best = population[0]
        if current_best.validation_loss < best_seen.validation_loss:
            best_seen = current_best.clone()
            best_generation = generation

        mean_loss = float(
            np.mean([item.validation_loss for item in population])
        )
        mean_accuracy = float(
            np.mean([item.validation_accuracy for item in population])
        )
        mean_hidden = float(
            np.mean([item.active_hidden_nodes for item in population])
        )
        mean_connections = float(
            np.mean([item.active_connections for item in population])
        )

        history.append(
            {
                "generation": generation,
                "best_validation_loss": current_best.validation_loss,
                "best_validation_accuracy": current_best.validation_accuracy,
                "mean_validation_loss": mean_loss,
                "mean_validation_accuracy": mean_accuracy,
                "best_hidden_nodes": current_best.active_hidden_nodes,
                "best_connections": current_best.active_connections,
                "mean_hidden_nodes": mean_hidden,
                "mean_connections": mean_connections,
                "accepted_operation": mutation_name if offspring else "none",
            }
        )

    # Further train the selected network on the training set.
    # Unlike the original EPNet paper, the validation set is kept separate
    # so that BP and EPNet use the same evaluation protocol.
    best_seen = partial_train(
        best_seen,
        tensors["x_train"],
        tensors["y_train"],
        config.final_training_epochs,
        config.learning_rate,
    )
    best_seen = evaluate_validation(
        best_seen,
        tensors["x_validation"],
        tensors["y_validation"],
    )

    test_loss, test_accuracy = evaluate(
        best_seen, tensors["x_test"], tensors["y_test"]
    )

    test_model = MaskedNetwork(best_seen)
    test_model.eval()

    with torch.no_grad():
        test_logits = test_model(tensors["x_test"])
        test_predictions = torch.argmax(test_logits, dim=1)

    print(
        "True test classes:",
        torch.bincount(
            tensors["y_test"],
            minlength=dataset.number_of_classes,
        ).tolist(),
    )

    print(
        "Predicted test classes:",
        torch.bincount(
            test_predictions,
            minlength=dataset.number_of_classes,
        ).tolist(),
    )

    return EPNetResult(
        best_individual=best_seen,
        best_generation=best_generation,
        test_loss=test_loss,
        test_accuracy=test_accuracy,
        training_seconds=time.perf_counter() - start,
        history=history,
    )


def default_config_for_dataset(
    dataset_name: str,
    seed: int = 0,
) -> EPNetConfig:
    """
    Paper-informed defaults.

    Yao and Liu used 1-3 initial hidden nodes for breast cancer and 2-8 for
    diabetes, population size 20, and up to 500 generations. The default
    generation count is reduced to 100 for practical coursework execution.
    """
    if dataset_name == "breast_cancer":
        return EPNetConfig(
            initial_hidden_min=1,
            initial_hidden_max=3,
            max_hidden_nodes=8,
            seed=seed,
        )
    if dataset_name == "diabetes":
        return EPNetConfig(
            initial_hidden_min=2,
            initial_hidden_max=8,
            max_hidden_nodes=12,
            seed=seed,
        )
    raise ValueError(f"Unsupported dataset: {dataset_name}")
