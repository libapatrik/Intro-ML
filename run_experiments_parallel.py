import os
os.environ["JAX_PLATFORMS"] = "cpu"  # Metal has timeout issues with large parallel workloads

import jax
import jax.numpy as jnp
from jax import random
import numpy as np
import json
import time
from sklearn.datasets import fetch_openml

from nn import (
    init_network_params,
    forward,
    evaluate,
    train_test_split,
    fit_scaler,
    transform,
)
from nn import train

from nn import (
    optimizer_sweep, frequency_sweep, grid_search_cv_parallel,  # PARALLEL version
    generate_configs, filter_valid_configs,  # Config utilities
)

# =============================================================================
# CONFIGURATION
# =============================================================================
SEED = 42
OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# DATA LOADING
# =============================================================================
def load_mnist(n_samples: int = None):
    """Load and preprocess MNIST dataset."""
    print("Loading MNIST dataset...")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    X, y = mnist.data, mnist.target.astype(int)

    # Normalize to [0, 1]
    X = X / 255.0

    if n_samples is not None:
        X, y = X[:n_samples], y[:n_samples]

    print(f"MNIST loaded: {X.shape[0]} samples, {X.shape[1]} features")
    return jnp.array(X, dtype=jnp.float32), jnp.array(y, dtype=jnp.int32)


def generate_regression_data(k: int, n_samples: int = 2000, seed: int = 42):
    """Generate data for f_k(x) = sin(k * pi * x), x in [-1, 1]."""
    key = random.PRNGKey(seed)
    x = random.uniform(key, (n_samples, 1), minval=-1.0, maxval=1.0)
    y = jnp.sin(k * jnp.pi * x)
    return x, y


# =============================================================================
# RESULTS SUMMARY (for CV results)
# =============================================================================
def summarize_results_cv(results: list, task_type: str, top_n: int = 5):
    """Print summary of CV grid search results."""
    metric_name = "Accuracy" if task_type == "classification" else "RMSE"

    # Sort by mean metric
    if task_type == "classification":
        sorted_results = sorted(results, key=lambda r: r['mean_val_metric'], reverse=True)
    else:
        sorted_results = sorted(results, key=lambda r: r['mean_val_metric'])

    print(f"\n{'='*70}")
    print(f"TOP {top_n} CONFIGURATIONS (by {metric_name})")
    print(f"{'='*70}")

    for i, r in enumerate(sorted_results[:top_n]):
        mean = r['mean_val_metric']
        std = r['std_val_metric']
        print(f"\n{i+1}. {metric_name}: {mean:.4f} ± {std:.4f}")
        print(f"   Config: {r['config']}")
        if 'time' in r:
            print(f"   Time: {r['time']:.1f}s")


# =============================================================================
# QUESTION 2: MNIST CLASSIFICATION (PARALLEL)
# =============================================================================
def run_mnist_grid_search_cv_parallel(X, y, epochs: int = 15, k_folds: int = 5):
    """Question 2a: PARALLEL Grid search with k-fold CV for best MNIST hyperparameters."""
    print("\n" + "=" * 80)
    print(f"QUESTION 2A: MNIST PARALLEL GRID SEARCH WITH {k_folds}-FOLD CV")
    print("=" * 80)

    # param_grid = {
    #     "layer_sizes": [
    #         [784, 128, 10],
    #         [784, 256, 10],
    #         [784, 512, 10],
    #         [784, 256, 128, 10],
    #         [784, 512, 256, 10],
    #         [784, 256, 128, 64, 10],
    #     ],
    #     "activations": [
    #         ["relu", "log_softmax"],
    #         ["tanh", "log_softmax"],
    #         ["relu", "relu", "log_softmax"],
    #         ["tanh", "tanh", "log_softmax"],
    #         ["relu", "relu", "relu", "log_softmax"],
    #         ["tanh", "tanh", "tanh", "log_softmax"],
    #     ],
    #     "learning_rate":  [0.1, 0.01, 0.001],
    #     "batch_size": [32, 64, 128],
    #     "epochs": [epochs],
    #     "optimizer": ["adam", "sgd_momentum", "rmsprop", "sgd"],
    #     "l2_lambda": [0.0],
    # }

    # to check if it runs correctly
    param_grid = {
        "layer_sizes": [
            [784, 128, 10],
            [784, 256, 10],

        ],
        "activations": [
            ["relu", "log_softmax"],
            ["tanh", "log_softmax"],
        ],
        "learning_rate":  [0.1],
        "batch_size": [32, 64],
        "epochs": [epochs],
        "optimizer": ["adam"],
        "l2_lambda": [0.0],
    }

    # Count configs
    configs = filter_valid_configs(generate_configs(param_grid))
    n_configs = len(configs)

    print(f"Grid size: {n_configs} configurations")
    print(f"  - CV folds per config: {k_folds}")
    print(f"  - Total training runs: {n_configs * k_folds}")
    print(f"  - With parallelization: {n_configs} parallel batches of {k_folds} folds each")

    base_key = random.PRNGKey(SEED)

    start = time.time()
    best_config, results = grid_search_cv_parallel(
        X,
        y,
        param_grid,
        task_type="classification",
        k_folds=k_folds,
        base_key=base_key,
        verbose=True,
    )
    total_time = time.time() - start

    summarize_results_cv(results, "classification", top_n=10)

    avg_time_per_config = sum(r['time'] for r in results) / len(results)

    print(f"\n{'='*60}")
    print(f"PARALLEL EXECUTION COMPLETE")
    print(f"Total time: {total_time:.1f}s")
    print(f"Average time per config (parallel {k_folds} folds): {avg_time_per_config:.2f}s")
    print(f"{'='*60}")

    return best_config, results


# =============================================================================
# QUESTION 3: REGRESSION (PARALLEL)
# =============================================================================
def run_regression_grid_search_cv_parallel(k: int = 1, n_samples: int = 2000,
                                           epochs: int = 500, k_folds: int = 5):
    """Question 3a: PARALLEL Grid search with k-fold CV for f_k regression."""
    print("\n" + "=" * 80)
    print(f"QUESTION 3A: REGRESSION PARALLEL GRID SEARCH (k={k}) WITH {k_folds}-FOLD CV")
    print("=" * 80)

    # Generate data (scaling now happens inside each CV fold - see search_parallel.py)
    x, y = generate_regression_data(k, n_samples, seed=SEED)

    # param_grid = {
    #     "layer_sizes": [
    #         [1, 64, 1],
    #         [1, 128, 1],
    #         [1, 256, 1],
    #         [1, 128, 64, 1],
    #         [1, 256, 128, 1],
    #         [1, 256, 128, 64, 1],
    #     ],
    #     "activations": [
    #         ["relu", "linear"],
    #         ["tanh", "linear"],
    #         ["relu", "relu", "linear"],
    #         ["tanh", "tanh", "linear"],
    #         ["relu", "relu", "relu", "linear"],
    #         ["tanh", "tanh", "tanh", "linear"],
    #     ],
    #     "learning_rate": [0.01, 0.001, 0.0001],
    #     "batch_size": [32, 64],
    #     "epochs": [epochs],
    #     "optimizer": ["adam", "rmsprop", "sgd_momentum", "sgd"],
    #     "l2_lambda": [0.0],
    # }

    # check if runs correct
    param_grid = {
        "layer_sizes": [
            [1, 64, 1],
            [1, 128, 1],

        ],
        "activations": [
            ["relu", "linear"],
            ["tanh", "linear"],
        ],
        "learning_rate": [0.01],
        "batch_size": [32],
        "epochs": [epochs],
        "optimizer": ["adam"],
        "l2_lambda": [0.0],
    }

    # Count configs
    configs = filter_valid_configs(generate_configs(param_grid))
    n_configs = len(configs)

    print(f"Grid size: {n_configs} configurations")
    print(f"  - CV folds per config: {k_folds}")
    print(f"  - Total training runs: {n_configs * k_folds}")

    base_key = random.PRNGKey(SEED + k)

    start = time.time()
    best_config, results = grid_search_cv_parallel(
        x,  # ! Pass RAW data - scaling happens inside each fold
        y,
        param_grid,
        task_type="regression",
        k_folds=k_folds,
        base_key=base_key,
        verbose=True,
    )
    total_time = time.time() - start

    summarize_results_cv(results, "regression", top_n=10)

    print(f"\n{'='*60}")
    print(f"PARALLEL EXECUTION COMPLETE")
    print(f"Total time: {total_time:.1f}s")
    print(f"{'='*60}")

    # Compute scaler on full data for return (used later for test set evaluation)
    x_mean, x_std = fit_scaler(x)
    x_scaled = transform(x, x_mean, x_std)

    return best_config, results, (x_scaled, y, x_mean, x_std)


# =============================================================================
# QUESTION 3B: GRID SEARCH FOR k=10 
# =============================================================================
def run_regression_grid_search_k10(n_samples: int = 2000, epochs: int = 500, k_folds: int = 5):
    """Question 3b: Grid search specifically for k=10 (difficult frequency)."""
    print("\n" + "=" * 80)
    print(f"QUESTION 3B: GRID SEARCH FOR k=10 WITH {k_folds}-FOLD CV")
    print("=" * 80)

    # # Full parameter grid for k=10
    # param_grid = {
    #     "layer_sizes": [
    #         [1, 256, 1],
    #         [1, 512, 1],
    #         [1, 256, 256, 1],
    #         [1, 512, 256, 1],
    #     ],
    #     "activations": [
    #         ["relu", "linear"],
    #         ["tanh", "linear"],
    #         ["relu", "relu", "linear"],
    #         ["tanh", "tanh", "linear"],
    #     ],
    #     "learning_rate": [0.01, 0.001],
    #     "batch_size": [32],
    #     "epochs": [epochs],
    #     "optimizer": ["adam", "rmsprop"],
    #     "l2_lambda": [0.0],
    # } # takes around 12 mins

    # Full parameter grid for k=10
    param_grid = {
        "layer_sizes": [            # 3rd iteration update params
            [1, 256, 256, 1],        # current best
            [1, 512, 512, 1],        # wider best
            [1, 256, 256, 256, 1],   # wider best
        ],
        "activations": [
            ["relu", "linear"],
            ["tanh", "linear"],
            ["relu", "relu", "linear"],
            ["tanh", "tanh", "linear"],
        ],
        "learning_rate": [0.01, 0.001, 0.005],       # fine-tune around 0.01
        "batch_size": [32],
        "epochs": [epochs],
        "optimizer": ["adam", "rmsprop"],            # rmsprop seems to have an edge over adam
        "l2_lambda": [0.0],
    } # takes around ...


    # Generate k=10 data
    x, y = generate_regression_data(k=10, n_samples=n_samples, seed=SEED)

    configs = filter_valid_configs(generate_configs(param_grid))
    n_configs = len(configs)

    print(f"Grid size: {n_configs} configurations")
    print(f"  - CV folds per config: {k_folds}")
    print(f"  - Total training runs: {n_configs * k_folds}")

    base_key = random.PRNGKey(SEED + 10)

    start = time.time()
    best_config, results = grid_search_cv_parallel(
        x,  # Pass RAW data - scaling happens inside each fold
        y,
        param_grid,
        task_type="regression",
        k_folds=k_folds,
        base_key=base_key,
        verbose=True,
    )
    total_time = time.time() - start

    summarize_results_cv(results, "regression", top_n=10)

    print(f"\n{'='*60}")
    print(f"PARALLEL EXECUTION COMPLETE")
    print(f"Total time: {total_time:.1f}s")
    print(f"{'='*60}")

    # Compute scaler on full data for return
    x_mean, x_std = fit_scaler(x)
    x_scaled = transform(x, x_mean, x_std)

    return best_config, results, (x_scaled, y, x_mean, x_std)


def test_generalization_k10_to_k1(best_config_k10: dict, n_samples: int = 2000, epochs: int = 500):
    """Test if k=10 optimized config works for k=1."""
    print("\n" + "=" * 80)
    print("GENERALIZATION TEST: k=10 config on k=1 data")
    print("=" * 80)

    results = {}
    for k in [1, 10]:
        print(f"\nTraining for k={k}...")
        x, y = generate_regression_data(k, n_samples, seed=SEED)
        x_mean, x_std = fit_scaler(x)
        x_scaled = transform(x, x_mean, x_std)

        key = random.PRNGKey(SEED)
        X_train, X_val, y_train, y_val = train_test_split(key, x_scaled, y, test_size=0.2)

        params = init_network_params(
            key, best_config_k10['layer_sizes'], best_config_k10['activations']
        )

        final_params, history = train(
            params, X_train, y_train, X_val, y_val,
            activations=tuple(best_config_k10['activations']),
            task_type='regression',
            optimizer_name=best_config_k10['optimizer'],
            lr=best_config_k10['learning_rate'],
            batch_size=best_config_k10['batch_size'],
            epochs=epochs,
            l2_lambda=best_config_k10.get('l2_lambda', 0.0),
            key=key,
            verbose=True,
        )

        _, rmse = evaluate(
            final_params, X_val, y_val,
            tuple(best_config_k10['activations']), 'regression', 0.0
        )

        results[k] = {
            'rmse': float(rmse),
            'history': history,
        }
        print(f"k={k}: RMSE = {rmse:.4f}")

    print("\n" + "=" * 60)
    print("GENERALIZATION SUMMARY")
    print("=" * 60)
    print(f"  k=10 config on k=1:  RMSE = {results[1]['rmse']:.4f}")
    print(f"  k=10 config on k=10: RMSE = {results[10]['rmse']:.4f}")
    print("=" * 60)

    return results


# =============================================================================
# TRAINING BEST MODEL
# =============================================================================
def train_best_mnist_model(X_train, y_train, X_val, y_val, best_config: dict):
    """Train the best model with full history for plotting."""
    print("\n" + "=" * 80)
    print("TRAINING BEST MNIST MODEL")
    print("=" * 80)

    key = random.PRNGKey(SEED)
    params = init_network_params(
        key, best_config["layer_sizes"], best_config["activations"]
    )

    activations = tuple(best_config["activations"])
    final_params, history = train(
        params,
        X_train,
        y_train,
        X_val,
        y_val,
        activations=activations,
        task_type="classification",
        optimizer_name=best_config["optimizer"],
        lr=best_config["learning_rate"],
        batch_size=best_config["batch_size"],
        epochs=best_config["epochs"],
        key=key,
        verbose=True,
    )

    return final_params, history


# =============================================================================
# SAVE/LOAD UTILITIES
# =============================================================================
def _convert_to_serializable(obj):
    """Recursively convert JAX/numpy arrays to Python lists for JSON serialization."""
    if isinstance(obj, (jnp.ndarray, np.ndarray)):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: _convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        converted = [_convert_to_serializable(item) for item in obj]
        return converted if isinstance(obj, list) else converted
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    else:
        return obj


def save_results(results: dict, filename: str):
    """Save results to JSON file."""
    filepath = os.path.join(OUTPUT_DIR, filename)
    serializable = _convert_to_serializable(results)
    with open(filepath, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"Results saved to: {filepath}")


# =============================================================================
# MAIN EXPERIMENT
# =============================================================================
def run_all_mnist_experiments_parallel(n_samples: int = None, epochs: int = 15, k_folds: int = 5):
    """Run all MNIST experiments using PARALLEL grid search."""
    print("\n" + "#" * 80)
    print("# MNIST CLASSIFICATION EXPERIMENTS (PARALLEL)")
    print("#" * 80)

    # Load data
    X, y = load_mnist(n_samples)

    # Standard MNIST split
    X_train_full = X[:60000]
    y_train_full = y[:60000]
    X_test = X[60000:]
    y_test = y[60000:]

    # Split for optimizer sweep
    key = random.PRNGKey(SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        key, X_train_full, y_train_full, test_size=0.2
    )

    print(f"Data Splits:")
    print(f"  Training (for CV grid search): {X_train_full.shape[0]}")
    print(f"  Optimizer Exp Train:           {X_train.shape[0]}")
    print(f"  Optimizer Exp Val:             {X_val.shape[0]}")
    print(f"  Final Test Set (locked):       {X_test.shape[0]}")

    # 2a: PARALLEL Grid search with k-fold CV
    start = time.time()
    best_config, grid_results = run_mnist_grid_search_cv_parallel(
        X_train_full, y_train_full, epochs=epochs, k_folds=k_folds
    )
    grid_time = time.time() - start
    print(f"\nParallel grid search time: {grid_time:.1f}s")

    save_results(
        {
            "best_config": best_config,
            "grid_results": grid_results,
            "parallel": True,
        },
        "mnist_grid_search.json",
    )

    # 2b: Optimizer sweep - takes not that long
    best_architecture = {
        "layer_sizes": best_config["layer_sizes"],
        "activations": best_config["activations"],
    }
    start = time.time()
    optimizer_results = optimizer_sweep(
        X_train, y_train, X_val, y_val,
        best_architecture["layer_sizes"],
        best_architecture["activations"],
        task_type="classification",
        optimizers=["sgd", "sgd_momentum", "rmsprop", "adam"],
        batch_sizes=[32, 64, 128],
        learning_rates=[0.1, 0.01, 0.001, 0.0001],
        epochs=epochs,
        base_key=random.PRNGKey(SEED),
        verbose=True,
    )
    print(f"Optimizer sweep time: {time.time() - start:.1f}s")

    save_results(optimizer_results, "mnist_optimizer_sweep.json")

    # Train best model
    start = time.time()
    best_params, best_history = train_best_mnist_model(
        X_train, y_train, X_val, y_val, best_config
    )
    print(f"Best model training time: {time.time() - start:.1f}s")

    save_results(
        {
            "params": best_params,
            "history": best_history,
            "config": best_config,
        },
        "mnist_best_model.json",
    )

    return {
        "best_config": best_config,
        "grid_results": grid_results,
        "optimizer_results": optimizer_results,
        "best_params": best_params,
        "best_history": best_history,
    }


def run_all_regression_experiments_parallel(n_samples: int = 2000, epochs: int = 50, k_folds: int = 5):
    """Run all regression experiments using PARALLEL grid search."""
    print("\n" + "#" * 80)
    print("# REGRESSION EXPERIMENTS (PARALLEL)")
    print("#" * 80)

    # 3a: PARALLEL Grid search with k-fold CV for f_1
    start = time.time()
    best_config, grid_results, data = run_regression_grid_search_cv_parallel(
        k=1, n_samples=n_samples, epochs=epochs, k_folds=k_folds
    )
    grid_time = time.time() - start
    print(f"\nParallel regression grid search time: {grid_time:.1f}s")

    x_scaled, y, x_mean, x_std = data

    save_results(
        {
            "best_config": best_config,
            "grid_results": grid_results,
            "scaler": {"mean": x_mean, "std": x_std},
            "parallel": True,
        },
        "regression_grid_search.json",
    )

    # Optimizer sweep
    key = random.PRNGKey(SEED)
    X_train, X_val, y_train, y_val = train_test_split(key, x_scaled, y, test_size=0.2)

    best_architecture = {
        "layer_sizes": best_config["layer_sizes"],
        "activations": best_config["activations"],
    }
    start = time.time()
    optimizer_results = optimizer_sweep(
        X_train, y_train, X_val, y_val,
        best_architecture["layer_sizes"],
        best_architecture["activations"],
        task_type="regression",
        optimizers=["sgd", "sgd_momentum", "rmsprop", "adam"],
        batch_sizes=[32, 64],
        learning_rates=[0.01, 0.001, 0.0001],
        epochs=epochs,
        base_key=random.PRNGKey(SEED),
        verbose=True,
    )
    print(f"Regression optimizer sweep time: {time.time() - start:.1f}s")

    save_results(optimizer_results, "regression_optimizer_sweep.json")

    # 3b: Frequency sweep
    start = time.time()
    freq_results = frequency_sweep(
        k_values=[1, 2, 4, 8],
        layer_sizes=best_config["layer_sizes"],
        activations=best_config["activations"],
        optimizer_name=best_config["optimizer"],
        lr=best_config["learning_rate"],
        batch_size=best_config["batch_size"],
        epochs=epochs * 2,
        n_samples=n_samples,
        base_key=random.PRNGKey(SEED),
        verbose=True,
    )
    print(f"Frequency sweep time: {time.time() - start:.1f}s")

    save_results(freq_results, "frequency_sweep.json")

    return {
        "best_config": best_config,
        "grid_results": grid_results,
        "optimizer_results": optimizer_results,
        "freq_results": freq_results,
    }


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run experiments (PARALLEL)")
    parser.add_argument(
        "--task",
        choices=["mnist", "regression", "all"],
        default="all",
        help="Which experiments to run",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=None,
        help="Number of MNIST samples (None for all)",
    )
    parser.add_argument(
        "--epochs", type=int, default=15, help="Number of training epochs"
    )
    parser.add_argument(
        "--quick", action="store_true", help="Quick run with reduced parameters"
    )
    parser.add_argument(
        "--k10", action="store_true", help="Run k=10 grid search for Q3b"
    )

    args = parser.parse_args()

    if args.quick:
        args.n_samples = 10000
        args.epochs = 5

    # Handle k=10 grid search (Q3b) separately
    if args.k10:
        print("\n" + "#" * 80)
        print("# RUNNING k=10 GRID SEARCH FOR QUESTION 3B")
        print("#" * 80)
        k10_start = time.time()
        best_config_k10, grid_results_k10, data_k10 = run_regression_grid_search_k10(
            n_samples=2000, epochs=500, k_folds=5
        )
        save_results(
            {
                "best_config": best_config_k10,
                "grid_results": grid_results_k10,
                "k": 10,
            },
            "regression_grid_search_k10.json",
        )
        k10_time = time.time() - k10_start
        print(f"\nk=10 grid search completed in {k10_time:.1f}s ({k10_time/60:.1f} minutes)")
        print(f"Results saved to: {OUTPUT_DIR}/regression_grid_search_k10.json")
        exit(0)

    print("\n" + "=" * 80)
    print(f"RUNNING PARALLEL EXPERIMENTS: task={args.task}, epochs={args.epochs}")
    if args.n_samples:
        print(f"MNIST samples limited to: {args.n_samples}")
    print("=" * 80)

    total_start = time.time()
    results_summary = []

    if args.task in ["mnist", "all"]:
        print("\n" + "#" * 80)
        print("# STARTING MNIST EXPERIMENTS (PARALLEL)")
        print("#" * 80)
        mnist_start = time.time()
        mnist_results = run_all_mnist_experiments_parallel(
            n_samples=args.n_samples, epochs=args.epochs
        )
        mnist_time = time.time() - mnist_start
        results_summary.append(f"MNIST experiments (parallel): {mnist_time:.1f}s")

    if args.task in ["regression", "all"]:
        print("\n" + "#" * 80)
        print("# STARTING REGRESSION EXPERIMENTS (PARALLEL)")
        print("#" * 80)
        regression_start = time.time()
        regression_results = run_all_regression_experiments_parallel(
            n_samples=2000,
            epochs=args.epochs * 3,
        )
        regression_time = time.time() - regression_start
        results_summary.append(f"Regression experiments (parallel): {regression_time:.1f}s")

    print("\n" + "=" * 80)
    print("EXPERIMENT SUMMARY (PARALLEL EXECUTION)")
    print("=" * 80)
    for summary in results_summary:
        print(f"  - {summary}")
    print(
        f"\nTOTAL TIME: {time.time() - total_start:.1f}s ({(time.time() - total_start) / 60:.1f} minutes)"
    )
    print(f"Results saved to: {OUTPUT_DIR}/")
    print("=" * 80)
