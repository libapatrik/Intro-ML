import jax
import jax.numpy as jnp
from jax import random, lax, value_and_grad
from functools import partial
from typing import Dict, List, Tuple, Callable, NamedTuple
import itertools
import time


# ============================================================================
# CORE FUNCTIONS
# ============================================================================

"""
    Core functions for neural network training.
    Activations, weight init, forward pass, losses, etc.
"""

# Activation functions

def relu(x):
    return jnp.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + jnp.exp(-x))

def tanh(x):
    return jnp.tanh(x)

def linear(x):
    return x

def softmax(x):
    # numerically stable version
    x_shifted = x - jnp.max(x, axis=-1, keepdims=True)
    exp_x = jnp.exp(x_shifted)
    return exp_x / jnp.sum(exp_x, axis=-1, keepdims=True)

def log_softmax(x):
    # log-sum-exp trick for numerical stability
    c = jnp.max(x, axis=-1, keepdims=True)
    logsumexp = c + jnp.log(jnp.sum(jnp.exp(x - c), axis=-1, keepdims=True))
    return x - logsumexp

SIREN_OMEGA_0 = 30 # change the omega_0 = 30 change manually; a hyperparam to tune
def siren(x):
    """ Activations for for 3B sine fuction"""
    return jnp.sin(SIREN_OMEGA_0 * x) 

ACTIVATIONS = {
    "relu": relu,
    "sigmoid": sigmoid,
    "tanh": tanh,
    "linear": linear,
    "softmax": softmax,
    "log_softmax": log_softmax,
    "siren": siren,
}

def get_activation(name: str) -> Callable:
    return ACTIVATIONS[name]


# Weight initialization
# Using He for ReLU, Xavier for tanh/sigmoid

def he_init(key, fan_in: int, fan_out: int) -> jnp.ndarray:
    """He init - good for ReLU"""
    std = jnp.sqrt(2.0 / fan_in)
    return random.normal(key, (fan_in, fan_out)) * std

def xavier_init(key, fan_in: int, fan_out: int) -> jnp.ndarray:
    """Xavier/Glorot - good for tanh, sigmoid, log_softmax"""
    std = jnp.sqrt(2.0 / (fan_in + fan_out))
    return random.normal(key, (fan_in, fan_out)) * std
    # uniform variant
    # std = jnp.sqrt(6.0 / (fan_in + fan_out))
    # return random.uniform(key, (fan_in, fan_out), minval=-std, maxval=std) # bdd within [-std, std]

def siren_init(key, fan_in: int, fan_out: int, is_first_layer: bool = False) -> jnp.ndarray:
    """
    SIREN initialization found in Sitzmann et al. 2020
    First layer uses different scaling than hidden layers
    * Choosing omega_0 is a hyperparameter so can be tuned via grid search, we fix to 30 default
    """
    if is_first_layer:
        bound = 1.0 / fan_in
    else:
        # hidden layers scaled by omega_0
        bound = jnp.sqrt(6.0 / fan_in) / SIREN_OMEGA_0
    return random.uniform(key, (fan_in, fan_out), minval=-bound, maxval=bound)

def init_weight(key, fan_in: int, fan_out: int, activation: str, is_first_layer: bool = False) -> jnp.ndarray:
    """Pick the right initialization based on activation."""
    if activation == "relu":
        return he_init(key, fan_in, fan_out)
    elif activation == "siren":
        return siren_init(key, fan_in, fan_out, is_first_layer=is_first_layer)
    # default to xavier for tanh/sigmoid/etc
    return xavier_init(key, fan_in, fan_out)

def init_bias(fan_out: int) -> jnp.ndarray:
    return jnp.zeros((1, fan_out))



# Network and forward pass
def init_network_params(key, layer_sizes: List[int], activations: List[str]) -> Dict:
    """
    Create initial params for a fully connected net.
    Returns dict with W1, b1, W2, b2, etc.
    """
    num_layers = len(layer_sizes) - 1
    keys = random.split(key, num_layers)

    params = {}
    for i in range(num_layers):
        fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
        is_first = (i == 0)
        params[f"W{i + 1}"] = init_weight(keys[i], fan_in, fan_out, activations[i], is_first)
        params[f"b{i + 1}"] = init_bias(fan_out)

    return params


def forward(params: Dict, x: jnp.ndarray, activations: Tuple[str, ...]) -> jnp.ndarray:
    """Forward pass. Activations must be tuple for jit! """
    num_layers = len(activations)
    a = x

    for i in range(num_layers):
        W = params[f"W{i + 1}"]
        b = params[f"b{i + 1}"]
        z = jnp.dot(a, W) + b
        a = get_activation(activations[i])(z)

    return a


# Loss functions

def cross_entropy_loss(log_preds: jnp.ndarray, targets: jnp.ndarray) -> jnp.ndarray:
    """CE loss - expects log probs from log_softmax"""
    batch_size = log_preds.shape[0]

    # one-hot encode targets
    targets_onehot = jnp.zeros_like(log_preds)
    targets_onehot = targets_onehot.at[jnp.arange(batch_size), targets].set(1)

    return -jnp.sum(targets_onehot * log_preds) / batch_size


def mse_loss(preds: jnp.ndarray, targets: jnp.ndarray) -> jnp.ndarray:
    return jnp.mean((preds - targets) ** 2)


def l2_penalty(params: Dict) -> jnp.ndarray:
    """L2 reg on weights only (not biases)"""
    penalty = 0.0
    for key, value in params.items():
        if key.startswith("W"):
            penalty += jnp.sum(value**2)
    return 0.5 *penalty

# to fix the recomputing evaluate() issue
def compute_loss_from_preds(preds: jnp.ndarray, y: jnp.ndarray,
                            task_type: str) -> jnp.ndarray:
    """Compute loss from predictions (no forward pass)."""
    if task_type == "classification":
        return cross_entropy_loss(preds, y)
    else:
        return mse_loss(preds, y.reshape(preds.shape))


def compute_loss(params: Dict, x: jnp.ndarray, y: jnp.ndarray,
                 activations: Tuple[str, ...], task_type: str,
                 l2_lambda: float = 0.0) -> jnp.ndarray:
    """Main loss function - handles both classification and regression."""
    preds = forward(params, x, activations)
    loss = compute_loss_from_preds(preds, y, task_type)
    loss = loss + l2_lambda * l2_penalty(params)
    return loss


# Metrics

def accuracy(preds: jnp.ndarray, targets: jnp.ndarray) -> jnp.ndarray:
    predicted_labels = jnp.argmax(preds, axis=1)
    return jnp.mean(predicted_labels == targets)

def rmse(preds: jnp.ndarray, targets: jnp.ndarray) -> jnp.ndarray:
    error = preds - targets.reshape(preds.shape)
    return jnp.sqrt(jnp.mean(error**2))

def compute_metric(preds: jnp.ndarray, targets: jnp.ndarray, task_type: str) -> jnp.ndarray:
    if task_type == "classification":
        return accuracy(preds, targets)
    return rmse(preds, targets)


# Evaluation

@partial(jax.jit, static_argnames=["activations", "task_type"])
def evaluate(params: Dict, x: jnp.ndarray, y: jnp.ndarray,
             activations: Tuple[str, ...], task_type: str,
             l2_lambda: float = 0.0) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Returns (loss, metric) tuple. Single forward pass for efficiency."""
    preds = forward(params, x, activations)
    loss = compute_loss_from_preds(preds, y, task_type) + l2_lambda * l2_penalty(params)
    metric = compute_metric(preds, y, task_type)
    return loss, metric


# UTILS
def shuffle_data(key, x: jnp.ndarray, y: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Shuffle x and y together."""
    n = x.shape[0]
    perm = random.permutation(key, n)
    return x[perm], y[perm]


def get_batches(x: jnp.ndarray, y: jnp.ndarray, batch_size: int) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    Reshape into batches. Drops incomplete final batch.
    Returns (n_batches, batch_size, ...) arrays
    """
    n = x.shape[0]
    n_batches = n // batch_size
    n_use = n_batches * batch_size

    x_batched = x[:n_use].reshape(n_batches, batch_size, *x.shape[1:])
    y_batched = y[:n_use].reshape(n_batches, batch_size, *y.shape[1:])

    return x_batched, y_batched


def train_test_split(key, x: jnp.ndarray, y: jnp.ndarray,
                     test_size: float = 0.2) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    n = x.shape[0]
    perm = random.permutation(key, n)

    split_idx = int(n * (1 - test_size))
    train_idx = perm[:split_idx]
    test_idx = perm[split_idx:]

    return x[train_idx], x[test_idx], y[train_idx], y[test_idx]


# Standardization helpers; make StandardScaler

def fit_scaler(data: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Get mean/std for standardization"""
    mean = jnp.mean(data, axis=0)
    std = jnp.std(data, axis=0)
    std = jnp.where(std == 0, 1.0, std)  # avoid div by zero; force to 1 so it divides by 1 in transform
    return mean, std

def transform(data: jnp.ndarray, mean: jnp.ndarray, std: jnp.ndarray) -> jnp.ndarray:
    return (data - mean) / std