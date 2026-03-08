# Intro ML

A neural network implementation from scratch using pure JAX — no external deep learning frameworks.

## Features

- Feedforward neural networks with configurable architectures
- Activations: ReLU, Sigmoid, Tanh, Softmax, SIREN
- Optimizers: SGD, SGD with Momentum, RMSProp, Adam
- Grid search with parallel k-fold cross-validation (via `vmap`)
- Classification (MNIST) and regression experiments

## Requirements

```
jax
numpy
matplotlib
seaborn
scikit-learn
```

## Usage

Run the notebooks `classification.ipynb` and `regression.ipynb` to reproduce all experiments and results.
