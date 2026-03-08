import jax
import jax.numpy as jnp
from jax import random, lax, value_and_grad
from functools import partial
from typing import Dict, List, Tuple, Callable, NamedTuple
import itertools
import time

from core_functions import (
    init_network_params, compute_loss, evaluate,
    shuffle_data, get_batches, fit_scaler, transform
)
from training import make_update_fn, init_optimizer_state, train


# ============================================================================
# SEARCH & OPTIMIZATION
# ============================================================================
"""
Grid search and hyperparameter optimization utilities
"""

def generate_configs(param_grid):
    """Make all possible params combinations from a param_grid."""
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combinations = list(itertools.product(*values))
    return [dict(zip(keys, combo)) for combo in combinations]


def filter_valid_configs(configs):
    """Remove invalid configs where activations don't match layer_sizes, so code runs."""
    valid = []
    for cfg in configs:
        layer_sizes = cfg.get('layer_sizes', [])
        activations = cfg.get('activations', [])
        if len(activations) == len(layer_sizes) - 1:
            valid.append(cfg)
    return valid


def prepare_kfold_data(key, x, y, k_folds):
    """Prepare k-fold train/val splits must have consistent sizes for vmap
    Drop the remainder samples so that all n_used are validated"""
    n_samples = x.shape[0]
    fold_size = n_samples // k_folds
    n_use = fold_size * k_folds  # samples to cross-val

    indices = random.permutation(key, n_samples)[:n_use]  # shuffle and take first n_use

    x_trains, y_trains, x_vals, y_vals = [], [], [], []

    for i in range(k_folds):
        start = i * fold_size
        end = start + fold_size
        val_idx = indices[start:end]
        train_idx = jnp.concatenate([indices[:start], indices[end:]])

        x_trains.append(x[train_idx])
        y_trains.append(y[train_idx])
        x_vals.append(x[val_idx])
        y_vals.append(y[val_idx])

    return (jnp.stack(x_trains), jnp.stack(y_trains),
            jnp.stack(x_vals), jnp.stack(y_vals))


def init_params_for_folds(key, k_folds, layer_sizes, activations):
    keys = random.split(key, k_folds)

    # Get structure from first, then collect all
    all_params = None
    for i in range(k_folds):
        params_i = init_network_params(keys[i], layer_sizes, activations)
        if all_params is None:
            all_params = {k: [v] for k, v in params_i.items()}
        else:
            for k in params_i:
                all_params[k].append(params_i[k])

    return {k: jnp.stack(v, axis=0) for k, v in all_params.items()}


def make_parallel_train_fn(activations, task_type, optimizer_name, lr,
                           batch_size, epochs, l2_lambda):
    """Factory function to create vmapped, JIT-compiled training function for parallel folds
    - JAX needs hyperparams to be fixed at compile time
    -  1. Defines train_one_fold - trains a single fold
    -  2. Wraps it with jax.vmap - parallelizes across folds
    -  3. Wraps with jax.jit - compiles for speed"""
    update_fn = make_update_fn(optimizer_name, lr)

    def train_one_fold(key, params, x_train, y_train, x_val, y_val):
        if task_type == 'regression':
            mean, std = fit_scaler(x_train)
            x_train = transform(x_train, mean, std)
            x_val = transform(x_val, mean, std)

        opt_state = init_optimizer_state(optimizer_name, params)

        def epoch_body(epoch_idx, carry):
            params, opt_state, key = carry
            key, subkey = random.split(key)
            x_shuffled, y_shuffled = shuffle_data(subkey, x_train, y_train)
            x_batches, y_batches = get_batches(x_shuffled, y_shuffled, batch_size)
            n_batches = x_batches.shape[0]

            def batch_body(batch_idx, inner_carry):
                params, opt_state = inner_carry
                x_batch = x_batches[batch_idx]
                y_batch = y_batches[batch_idx]

                def loss_fn(p):
                    return compute_loss(p, x_batch, y_batch, activations, task_type, l2_lambda)

                _, grads = jax.value_and_grad(loss_fn)(params)
                return update_fn(params, grads, opt_state)

            params, opt_state = lax.fori_loop(0, n_batches, batch_body, (params, opt_state))
            return params, opt_state, key

        final_params, _, _ = lax.fori_loop(0, epochs, epoch_body, (params, opt_state, key))
        val_loss, val_metric = evaluate(final_params, x_val, y_val, activations, task_type, l2_lambda)
        # ? NOTE: Valid loss is not comparable between different l2_lambda's, but CV runs told us l2_lambda=0
        return val_loss, val_metric

    return jax.jit(jax.vmap(train_one_fold, in_axes=(0, 0, 0, 0, 0, 0)))


# For 1-config put everything together
def cross_validate_parallel(x, y, config, task_type, k_folds=5, base_key=None):
    """Run k-fold CV with all folds trained in parallel via vmap."""
    if base_key is None:
        base_key = random.PRNGKey(42)
    key = base_key

    layer_sizes = config['layer_sizes']
    activations = tuple(config['activations'])
    optimizer_name = config['optimizer']
    lr = config['learning_rate']
    batch_size = config['batch_size']
    epochs = config['epochs']
    l2_lambda = config.get('l2_lambda', 0.0)

    key, k1 = random.split(key)
    x_trains, y_trains, x_vals, y_vals = prepare_kfold_data(k1, x, y, k_folds)

    key, k2 = random.split(key)
    all_params = init_params_for_folds(k2, k_folds, layer_sizes, list(activations))

    parallel_train = make_parallel_train_fn(
        activations, task_type, optimizer_name, lr, batch_size, epochs, l2_lambda
    )

    keys = random.split(key, k_folds)
    val_losses, val_metrics = parallel_train(keys, all_params, x_trains, y_trains, x_vals, y_vals)

    return {
        'config': config,
        'mean_val_metric': float(jnp.mean(val_metrics)),
        'std_val_metric': float(jnp.std(val_metrics)),
        'mean_val_loss': float(jnp.mean(val_losses)),
        'std_val_loss': float(jnp.std(val_losses)),
        'fold_metrics': [float(m) for m in val_metrics],
    }


# Runs over all configs
def grid_search_cv_parallel(x, y, param_grid, task_type, k_folds=5, base_key=None, verbose=True):
    """
    Grid search with k-fold CV. Each config's folds train in parallel via vmap.
    Configs are processed sequentially (different shapes can't be vmapped).
    """
    if base_key is None:
        base_key = random.PRNGKey(42)
    key = base_key

    configs = filter_valid_configs(generate_configs(param_grid))

    if verbose:
        print(f"Parallel Grid Search: {len(configs)} configs, {k_folds}-fold CV each")
        metric_name = "ACC" if task_type == 'classification' else "RMSE"

    results = []
    best_score = -float('inf') if task_type == 'classification' else float('inf')
    best_config = None
    total_start = time.time()

    for i, config in enumerate(configs):
        key, subkey = random.split(key)
        start_time = time.time()

        if verbose:
            jit_note = " (JIT compiling...)" if i == 0 else ""
            print(f"  Config {i + 1}/{len(configs)}: lr={config['learning_rate']}, bs={config['batch_size']}, "
                  f"layers={config['layer_sizes']}{jit_note}", flush=True)

        result = cross_validate_parallel(x, y, config, task_type, k_folds, base_key=subkey)
        result['time'] = time.time() - start_time
        results.append(result)

        score = result['mean_val_metric']
        is_better = (score > best_score) if task_type == 'classification' else (score < best_score)
        if is_better:
            best_score = score
            best_config = config

        if verbose:
            print(
                f"[{i + 1}/{len(configs)}] {metric_name}: {score:.4f} ± {result['std_val_metric']:.4f} ({result['time']:.1f}s)")

    if verbose:
        print(f"\nBest: {best_config}")
        print(f"Best {metric_name}: {best_score:.4f} | Total: {time.time() - total_start:.1f}s")

    return best_config, results


# --- Optimizer comparison sweep ---

def optimizer_sweep(x_train: jnp.ndarray,
                    y_train: jnp.ndarray,
                    x_val: jnp.ndarray,
                    y_val: jnp.ndarray,
                    layer_sizes: List[int],
                    activations: List[str],
                    task_type: str,
                    optimizers: List[str],
                    batch_sizes: List[int],
                    learning_rates: List[float],
                    epochs: int = 15,
                    l2_lambda: float = 0.0,
                    base_key: jnp.ndarray = None,
                    verbose: bool = True) -> Dict[str, List[Dict]]:
    """Compare different optimizers with various batch sizes and learning rates"""
    if base_key is None:
        base_key = random.PRNGKey(42)

    activations_tuple = tuple(activations)
    all_results = {}

    for opt_name in optimizers:
        if verbose:
            print(f"\n{'=' * 60}")
            print(f"OPTIMIZER: {opt_name.upper()}")
            print(f"{'=' * 60}")

        opt_results = []
        n_exp = len(batch_sizes) * len(learning_rates)
        count = 0

        for bs in batch_sizes:
            for lr in learning_rates:
                count += 1
                key, base_key = random.split(base_key)

                if verbose:
                    print(f"  Training {count}/{n_exp}: bs={bs}, lr={lr}...", flush=True)

                params = init_network_params(key, layer_sizes, activations)

                t0 = time.time()
                final_params, history = train(
                    params, x_train, y_train, x_val, y_val,
                    activations_tuple, task_type, opt_name, lr,
                    bs, epochs, l2_lambda, key, verbose=False
                )
                elapsed = time.time() - t0

                val_loss, val_metric = evaluate(
                    final_params, x_val, y_val, activations_tuple, task_type, l2_lambda
                )

                opt_results.append({
                    'batch_size': bs,
                    'learning_rate': lr,
                    'history': history,
                    'total_time': elapsed,
                    'final_val_loss': float(val_loss),
                    'final_val_metric': float(val_metric),
                    'final_val_acc': float(val_metric),  # compat
                })

                if verbose:
                    mname = "Acc" if task_type == "classification" else "RMSE"
                    print(f"[{count}/{n_exp}] bs={bs}, lr={lr} -> Val {mname}: {val_metric:.4f} ({elapsed:.1f}s)")

        all_results[opt_name] = {
            'optimizer': opt_name,
            'experiments': opt_results,
            'batch_sizes': batch_sizes,
            'learning_rates': learning_rates,
            'task_type': task_type,
        }

    return all_results


# --- Frequency sweep for regression (test on f_k(x) = sin(k*pi*x)) ---

def frequency_sweep(k_values: List[int], layer_sizes: List[int], activations: List[str],
                    optimizer_name: str, lr: float, batch_size: int, epochs: int,
                    n_samples: int = 2000, l2_lambda: float = 0.0,
                    base_key: jnp.ndarray = None, verbose: bool = True) -> List[Dict]:
    """Test how well the model fits sinusoids of different frequencies"""
    if base_key is None:
        base_key = random.PRNGKey(42)

    activations_tuple = tuple(activations)
    results = []

    for k in k_values:
        if verbose:
            print(f"\n{'=' * 40}")
            print(f"Testing k={k}")
            print(f"{'=' * 40}")

        # generate sin data
        key, base_key = random.split(base_key)
        x = random.uniform(key, (n_samples, 1), minval=-1.0, maxval=1.0)
        y = jnp.sin(k * jnp.pi * x)

        # train/val split
        key, base_key = random.split(base_key)
        n_train = int(0.8 * n_samples)
        perm = random.permutation(key, n_samples)
        x_train, x_val = x[perm[:n_train]], x[perm[n_train:]]
        y_train, y_val = y[perm[:n_train]], y[perm[n_train:]]

        # standardize input
        x_mean, x_std = jnp.mean(x_train), jnp.std(x_train)
        x_train_scaled = (x_train - x_mean) / x_std
        x_val_scaled = (x_val - x_mean) / x_std

        key, base_key = random.split(base_key)
        params = init_network_params(key, layer_sizes, activations)

        final_params, history = train(
            params, x_train_scaled, y_train, x_val_scaled, y_val,
            activations_tuple, 'regression', optimizer_name, lr,
            batch_size, epochs, l2_lambda, key, verbose=verbose
        )

        val_loss, val_rmse = evaluate(
            final_params, x_val_scaled, y_val,
            activations_tuple, 'regression', l2_lambda
        )

        results.append({
            'k': k,
            'val_loss': float(val_loss),
            'val_rmse': float(val_rmse),
            'history': history,
            'x_val': x_val,
            'y_val': y_val,
            'x_val_scaled': x_val_scaled,
            'params': final_params,
        })

        if verbose:
            print(f"Final RMSE for k={k}: {val_rmse:.4f}")

    return results