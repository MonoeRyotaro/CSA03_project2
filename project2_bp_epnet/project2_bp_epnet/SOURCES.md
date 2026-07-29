# Sources, attribution, and modifications

## 1. Yao and Liu (1997)

Xin Yao and Yong Liu, "A New Evolutionary System for Evolving Artificial
Neural Networks," IEEE Transactions on Neural Networks, vol. 8, no. 3,
pp. 694-713, 1997.

Used for:

- selection of Breast Cancer Wisconsin (Original) and Pima Indians Diabetes;
- dataset descriptions;
- fixed row boundaries for training, validation, and testing on p. 703;
- the broader comparison between fixed BP networks and evolved networks.

No source code was copied from the paper.

## 2. UCI Breast Cancer Wisconsin (Original)

Official dataset page:

https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original

Dataset ID: 15  
Creator: William H. Wolberg  
DOI: 10.24432/C5HP4Z  
License shown by UCI: CC BY 4.0

Used in:

- `src/datasets.py`, function `load_breast_cancer()`.

Reused pattern:

```python
from ucimlrepo import fetch_ucirepo
dataset = fetch_ucirepo(id=15)
```

Modifications:

- validated the expected 699 x 9 shape;
- converted original class values 2 and 4 to class indices 0 and 1;
- saved an inspectable local CSV copy;
- applied the paper's fixed row split;
- fitted imputation and scaling only on training rows.

## 3. OpenML Pima Indians Diabetes

Dataset page:

https://www.openml.org/d/37

Dataset ID: 37  
Title: Pima Indians Diabetes Database  
Original donor: Vincent Sigillito  
Original source: National Institute of Diabetes and Digestive and Kidney Diseases

Used in:

- `src/datasets.py`, function `load_diabetes()`.

Retrieval uses scikit-learn's public API:

```python
from sklearn.datasets import fetch_openml
dataset = fetch_openml(data_id=37, as_frame=True)
```

Modifications:

- validated the expected 768 x 8 shape;
- converted textual classes to 0 and 1;
- saved an inspectable local CSV copy;
- applied the paper's fixed row split;
- fitted scaling only on training rows.

Reason for OpenML:

The current UCI page called "Diabetes" is a different time-series patient-record
dataset. OpenML ID 37 identifies the 768-row Pima Indians classification dataset
described in Yao and Liu (1997).

## 4. PyTorch official optimization tutorial

https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html

Used in:

- `src/fixed_network.py`.

The standard training-loop pattern was adapted:

```python
optimizer.zero_grad()
prediction = model(x)
loss = loss_function(prediction, y)
loss.backward()
optimizer.step()
```

Modifications:

- one fixed hidden layer with sigmoid activation;
- full-batch training for these small datasets;
- validation-loss checkpoint selection;
- early stopping;
- repeated runs and history recording.

PyTorch documentation and examples are provided under the PyTorch documentation
terms stated by the project.

## 5. scikit-learn public APIs

Used APIs:

- `sklearn.datasets.fetch_openml`
- `sklearn.impute.SimpleImputer`
- `sklearn.preprocessing.MinMaxScaler`

Documentation:

https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_openml.html
https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html
https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html

No scikit-learn source code was copied. Only documented public APIs are called.


## 6. EPNet implementation

Primary algorithm source:

Xin Yao and Yong Liu, "A New Evolutionary System for Evolving Artificial
Neural Networks," IEEE Transactions on Neural Networks, 8(3), 694-713, 1997.

Used in:

- `src/epnet.py`;
- `run_epnet.py`.

Paper elements implemented:

- population initialization;
- simultaneous representation of architecture and weights;
- partial BP training;
- validation-set fitness;
- rank-based selection;
- sequential preference for node/connection deletion before addition;
- node splitting for hidden-node addition;
- further training after evolution.

No code was copied from the paper because the paper contains no source code.

### Public implementation reviewed

Hichame Moriceau, "Evolutionary-neural-networks":
https://github.com/HichameMoriceau/Evolutionary-neural-networks

License: MIT.

This repository was reviewed as a public example of simultaneous optimization
of neural-network weights and architecture. Its C++/Qt implementation was not
copied into this Python project because it implements PSO, DE, AIS, and NEAT
rather than Yao and Liu's EPNet mutation sequence. It informed the project
organization and the practice of recording topology, accuracy, and repeated
benchmark results.

### PyTorch pruning reference

Official PyTorch pruning tutorial:
https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html

The tutorial demonstrates representing removed connections with binary masks.
`src/epnet.py` uses the same general mask concept, but implements the mask
operations directly because EPNet must also add connections and hidden nodes.
No tutorial source block was copied verbatim.

### Explicit approximations

- Gaussian weight perturbation substitutes for the full simulated-annealing
  implementation.
- Random eligible connection selection substitutes for Equation (2)'s
  nonconvergent significance test.
- A fixed maximum hidden capacity plus masks substitutes for dynamically
  resizing every tensor after each mutation.
