# Project 2: Fixed Neural Network with BP

This project implements the fixed-neural-network side of the comparison required
in Project 2. It downloads the two classification datasets used by Yao and Liu
(1997), preserves their original row order, applies the paper's train/validation/
test boundaries, and trains a fixed network using standard backpropagation.

## Datasets

1. Breast Cancer Wisconsin (Original)
   - UCI dataset ID: 15
   - 699 rows, 9 input attributes
   - Split from Yao and Liu (1997), p. 703:
     - rows 1-349: training
     - rows 350-524: validation
     - rows 525-699: testing

2. Pima Indians Diabetes
   - OpenML dataset ID: 37
   - 768 rows, 8 input attributes
   - Split from Yao and Liu (1997), p. 703:
     - rows 1-384: training
     - rows 385-576: validation
     - rows 577-768: testing

The data directory is intentionally empty at first. Running the program downloads
the data and saves local CSV copies there.

## Setup on Windows

```powershell
cd project2_bp_revised
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Download and inspect the data

```powershell
python download_data.py
```

Expected files:

```text
data/
  breast_cancer_uci15.csv
  pima_diabetes_openml37.csv
```

## Quick test

```powershell
python run_bp.py --dataset breast_cancer --runs 1 --epochs 100
python run_bp.py --dataset diabetes --runs 1 --epochs 100
```

## Main experiment

```powershell
python run_bp.py --dataset all --runs 10 --epochs 1000
```

## Important implementation choices

- The network architecture is fixed during learning.
- One hidden layer and sigmoid activation are used.
- Cross-entropy is used for classification.
- SGD updates the weights after `loss.backward()`.
- The best epoch is selected using validation loss.
- Test data are used only after model selection.
- Missing values and input scaling are fitted using training data only.
- The same prepared arrays can later be passed to the EPNet implementation.

See `SOURCES.md` for exact attribution and modification details.


# EPNet implementation

The project now also includes a coursework-oriented EPNet implementation.

## Quick EPNet test

```powershell
python run_epnet.py --dataset breast_cancer --runs 1 --generations 10
python run_epnet.py --dataset diabetes --runs 1 --generations 10
```

A quick test uses only 10 generations, so it confirms operation but is not a
final experimental result.

## Longer EPNet experiment

```powershell
python run_epnet.py --dataset all --runs 10 --generations 100
```

EPNet is much slower than ordinary BP because a population of networks is
partially trained and evaluated repeatedly.

## Implemented EPNet elements

- population size 20 by default;
- sigmoid feed-forward networks;
- architecture and weights stored together;
- validation loss as fitness;
- rank-based selection;
- partial BP training;
- hidden-node deletion;
- connection deletion;
- connection addition;
- hidden-node addition by node splitting;
- deletion attempted before addition;
- compactness statistics recorded for every generation.

## Differences from the exact 1997 system

This code is not the original authors' implementation. No source code was
published with the paper.

- The simulated-annealing stage is approximated by Gaussian weight
  perturbation followed by partial BP training.
- Connection deletion/addition uses random eligible connections instead of
  the paper's nonconvergent statistical significance test.
- The paper allowed up to 500 generations; the practical default is 100.
- The model uses a fixed maximum hidden-node capacity with masks so that
  topology mutation remains easy to inspect in Python.

These differences are intentionally documented and must be mentioned in the
report. The program should be described as a practical or simplified
reimplementation of EPNet, not an exact reproduction of the original software.
