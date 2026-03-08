import jax
import jax.numpy as jnp
from jax import random, lax, value_and_grad
from functools import partial
from typing import Dict, List, Tuple, Callable, NamedTuple
import itertools
import time

from core_functions import compute_loss, evaluate, shuffle_data, get_batches

# ============================================================================
# TRAINING
# ============================================================================
"""
Training loop and optimizers
Define everything as functions; JAX is functional
"""

# Optimizer states

class SGDState(NamedTuple):
    pass  # no state needed

class SGD_MomentumState(NamedTuple):
    velocity: dict

class RMSPropState(NamedTuple):
    cache: dict

class AdamState(NamedTuple):
    m: dict   # first moment
    v: dict   # second moment
    t: int    # timestep


# Optimizer init
def init_sgd_state(params):
    return SGDState()

def init_sgd_momentum_state(params):
    return SGD_MomentumState(velocity={k: jnp.zeros_like(v) for k, v in params.items()})

def init_rmsprop_state(params):
    return RMSPropState(cache={k: jnp.zeros_like(v) for k, v in params.items()})

def init_adam_state(params):
    return AdamState(
        m={k: jnp.zeros_like(v) for k, v in params.items()},
        v={k: jnp.zeros_like(v) for k, v in params.items()},
        t=0
    )

INIT_STATE_FNS = {
    'sgd': init_sgd_state,
    'sgd_momentum': init_sgd_momentum_state,
    'rmsprop': init_rmsprop_state,
    'adam': init_adam_state,
}

def init_optimizer_state(optimizer_name, params):
    return INIT_STATE_FNS[optimizer_name](params)


# Optimizer update rules
def sgd_update(params, grads, state, lr):
    new_params = {k: params[k] - lr * grads[k] for k in params}
    return new_params, state

def sgd_momentum_update(params, grads, state, lr, momentum=0.9):
    new_velocity, new_params = {}, {}
    for k in params:
        v = momentum * state.velocity[k] - lr * grads[k]
        new_velocity[k] = v
        new_params[k] = params[k] + v
    return new_params, SGD_MomentumState(velocity=new_velocity)

def rmsprop_update(params, grads, state, lr, beta=0.9, eps=1e-8):
    new_cache, new_params = {}, {}
    for k in params:
        c = beta * state.cache[k] + (1 - beta) * grads[k] ** 2
        new_cache[k] = c
        new_params[k] = params[k] - lr * grads[k] / (jnp.sqrt(c) + eps)
    return new_params, RMSPropState(cache=new_cache)

def adam_update(params, grads, state, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    t = state.t + 1
    new_m, new_v, new_params = {}, {}, {}
    for k in params:
        # update biased moments
        m_k = beta1 * state.m[k] + (1 - beta1) * grads[k]
        v_k = beta2 * state.v[k] + (1 - beta2) * grads[k] ** 2
        # bias correction
        m_hat = m_k / (1 - beta1 ** t)
        v_hat = v_k / (1 - beta2 ** t)
        new_m[k] = m_k
        new_v[k] = v_k
        new_params[k] = params[k] - lr * m_hat / (jnp.sqrt(v_hat) + eps)
    return new_params, AdamState(m=new_m, v=new_v, t=t)


def make_update_fn(optimizer_name, lr, **kwargs):
    """Factory to create optimizer update fn with baked-in hyperparams."""
    if optimizer_name == 'sgd':
        return lambda p, g, s: sgd_update(p, g, s, lr)
    elif optimizer_name == 'sgd_momentum':
        mom = kwargs.get('momentum', 0.9)
        return lambda p, g, s: sgd_momentum_update(p, g, s, lr, mom)
    elif optimizer_name == 'rmsprop':
        beta = kwargs.get('beta', 0.9)
        eps = kwargs.get('eps', 1e-8)
        return lambda p, g, s: rmsprop_update(p, g, s, lr, beta, eps)
    elif optimizer_name == 'adam':
        b1, b2 = kwargs.get('beta1', 0.9), kwargs.get('beta2', 0.999)
        eps = kwargs.get('eps', 1e-8)
        return lambda p, g, s: adam_update(p, g, s, lr, b1, b2, eps)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


# Training step - jitted for speed
# NOTE: we use a factory because activations/task_type need to be static for jit

def make_training_step(activations, task_type, l2_lambda, update_fn):
    """Returns a jitted training step function."""
    @jax.jit # as jit_step()
    def step(params, opt_state, x_batch, y_batch):
        def loss_fn(p):
            return compute_loss(p, x_batch, y_batch, activations, task_type, l2_lambda)
        loss, grads = value_and_grad(loss_fn)(params)
        new_params, new_state = update_fn(params, grads, opt_state)
        return new_params, new_state, loss
    return step


def train_epoch(params, opt_state, x_batches, y_batches,
                activations, task_type, l2_lambda, update_fn, jit_step=None):
    """Run one epoch over all batches."""
    if jit_step is None:
        jit_step = make_training_step(activations, task_type, l2_lambda, update_fn)

    n_batches = x_batches.shape[0]
    total_loss = 0.0
    for i in range(n_batches):
        params, opt_state, loss = jit_step(params, opt_state, x_batches[i], y_batches[i])
        total_loss += loss
    return params, opt_state, total_loss / n_batches


# Main training functions
def train(params, x_train, y_train, x_val, y_val, activations, task_type,
          optimizer_name, lr, batch_size, epochs, l2_lambda=0.0, key=None,
          verbose=True, **optimizer_kwargs):
    """Full training loop with history tracking
    - For regression it expects scaled data """
    if key is None:
        key = random.PRNGKey(0)

    opt_state = init_optimizer_state(optimizer_name, params)
    update_fn = make_update_fn(optimizer_name, lr, **optimizer_kwargs)
    jit_step = make_training_step(activations, task_type, l2_lambda, update_fn)

    history = {'train_loss': [], 'train_metric': [], 'val_loss': [], 'val_metric': []}
    metric_name = "ACC" if task_type == 'classification' else "RMSE"

    for epoch in range(epochs):
        key, subkey = random.split(key)
        x_shuffled, y_shuffled = shuffle_data(subkey, x_train, y_train)
        x_batches, y_batches = get_batches(x_shuffled, y_shuffled, batch_size)

        params, opt_state, _ = train_epoch(
            params, opt_state, x_batches, y_batches,
            activations, task_type, l2_lambda, update_fn, jit_step
        )

        train_loss, train_metric = evaluate(params, x_train, y_train, activations, task_type, l2_lambda)
        history['train_loss'].append(float(train_loss))
        history['train_metric'].append(float(train_metric))

        val_msg = ""
        if x_val is not None:
            val_loss, val_metric = evaluate(params, x_val, y_val, activations, task_type, l2_lambda)
            history['val_loss'].append(float(val_loss))
            history['val_metric'].append(float(val_metric))
            val_msg = f" | Val Loss: {val_loss:.4f}, Val {metric_name}: {val_metric:.4f}"

        if verbose:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {train_loss:.4f}, {metric_name}: {train_metric:.4f}{val_msg}")

    return params, history


def train_fast(params, x_train, y_train, activations, task_type,
               optimizer_name, lr, batch_size, epochs, l2_lambda=0.0, key=None):
    """Fast training - no history, no validation. For hyperparameter search."""
    if key is None:
        key = random.PRNGKey(0)

    opt_state = init_optimizer_state(optimizer_name, params)
    update_fn = make_update_fn(optimizer_name, lr)
    jit_step = make_training_step(activations, task_type, l2_lambda, update_fn)

    for epoch in range(epochs):
        key, subkey = random.split(key)
        x_shuffled, y_shuffled = shuffle_data(subkey, x_train, y_train)
        x_batches, y_batches = get_batches(x_shuffled, y_shuffled, batch_size)
        params, opt_state, _ = train_epoch(
            params, opt_state, x_batches, y_batches,
            activations, task_type, l2_lambda, update_fn, jit_step
        )
    return params