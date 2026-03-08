import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# COLOR SCHEME
# =============================================================================
_PALETTE = sns.color_palette("colorblind", 10).as_hex()
OPTIMIZER_COLORS = dict(zip(['sgd', 'sgd_momentum', 'rmsprop', 'adam'], _PALETTE[:4]))
BATCH_SIZE_COLORS = dict(zip([32, 64, 128, 256, 512], _PALETTE[:5]))
LR_LINESTYLES = ['-', '--', '-.', ':']

def get_optimizer_color(name: str) -> str:
    return OPTIMIZER_COLORS.get(name, '#808080')

def get_batch_color(size: int) -> str:
    return BATCH_SIZE_COLORS.get(size, '#808080')


def plot_learning_curves(history: Dict, title: str = "Learning Curves",
                         metric_name: str = None, task_type: str = "classification",
                         save_path: str = None):
    """Plot training and validation loss/metrics over epochs.
        save_path: Optional path to save the figure (e.g., 'figures/learning_curves.pdf')
    """
    if metric_name is None:
        metric_name = "Accuracy" if task_type == "classification" else "RMSE"
    train_loss = history.get('train_loss', [])
    val_loss = history.get('val_loss', [])
    train_metric = history.get('train_metric', [])
    val_metric = history.get('val_metric', [])

    if not train_loss or not train_metric:
        print("History missing 'train_loss' or 'train_metric'")
        return

    epochs = range(1, len(train_loss) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Loss
    ax1.plot(epochs, train_loss, 'b-', label='Training Loss', linewidth=2)
    if val_loss:
        ax1.plot(epochs, val_loss, 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Loss', fontsize=11)
    ax1.set_title('Loss over Epochs', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Metric
    ax2.plot(epochs, train_metric, 'b-', label=f'Training {metric_name}', linewidth=2)
    if val_metric:
        ax2.plot(epochs, val_metric, 'r-', label=f'Validation {metric_name}', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel(metric_name, fontsize=11)
    ax2.set_title(f'{metric_name} over Epochs', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=1000, bbox_inches='tight', format='pdf')
        print(f"Figure saved to: {save_path}")
    plt.show()


def create_heatmap_matrix(experiments: List[Dict], batch_sizes: List[int],
                         learning_rates: List[float], metric: str) -> np.ndarray:
    """Create matrix for heatmap visualization."""
    matrix = np.zeros((len(batch_sizes), len(learning_rates)))
    bs_to_i = {bs: i for i, bs in enumerate(batch_sizes)}
    lr_to_j = {lr: j for j, lr in enumerate(learning_rates)}

    for exp in experiments:
        i = bs_to_i[exp['batch_size']]
        j = lr_to_j[exp['learning_rate']]
        matrix[i, j] = exp[metric]

    return matrix


def filter_stable_experiments(experiments: List[Dict], max_loss: float = 5.0,
                              min_metric: float = None, task_type: str = 'classification') -> Tuple[List[Dict], int]:
    """Filter out diverged configurations."""
    if min_metric is None:
        min_metric = 0.5 if task_type == 'classification' else float('inf')

    if task_type == 'classification':
        good = [exp for exp in experiments
                if exp['final_val_loss'] < max_loss and exp['final_val_acc'] > min_metric]
    else:  # regression
        good = [exp for exp in experiments
                if exp['final_val_loss'] < max_loss and exp['final_val_metric'] < min_metric]

    return good, len(experiments) - len(good)


def plot_convergence_curves(results: Dict, save_path: str = None):
    """Plot loss and metric convergence curves (supports classification and regression)."""
    optimizer_name = results['optimizer']
    experiments = results['experiments']
    learning_rates = results['learning_rates']
    task_type = results.get('task_type', 'classification')

    good_experiments, n_filtered = filter_stable_experiments(experiments, task_type=task_type)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))
    title = f'Convergence Curves: {optimizer_name.upper()}'
    if n_filtered > 0:
        title += f' ({n_filtered} diverged configs filtered)'
    fig.suptitle(title, fontsize=16, fontweight='bold', y=1.02)

    # Plot helper
    lr_to_idx = {lr: i for i, lr in enumerate(learning_rates)}
    for exp in good_experiments:
        bs = exp['batch_size']
        lr = exp['learning_rate']
        color = get_batch_color(bs)
        linestyle = LR_LINESTYLES[lr_to_idx[lr] % len(LR_LINESTYLES)]
        label = f'bs={bs}, lr={lr}'

        # Loss
        epochs = range(1, len(exp['history']['val_loss']) + 1)
        ax1.plot(epochs, exp['history']['val_loss'], color=color,
                linestyle=linestyle, linewidth=2, alpha=0.7, label=label)

        # Metric (Accuracy or RMSE)
        ax2.plot(epochs, exp['history']['val_metric'], color=color,
                linestyle=linestyle, linewidth=2, alpha=0.7, label=label)

    ax1.set_xlabel('Epoch', fontsize=13)
    ax1.set_ylabel('Validation Loss', fontsize=13)
    ax1.set_title('Loss Convergence', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    if len(good_experiments) <= 12:
        ax1.legend(fontsize=9, loc='best')

    ax2.set_xlabel('Epoch', fontsize=13)
    metric_name = 'Accuracy' if task_type == 'classification' else 'RMSE'
    ax2.set_ylabel(f'Validation {metric_name}', fontsize=13)
    ax2.set_title(f'{metric_name} Convergence', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    if len(good_experiments) <= 12:
        ax2.legend(fontsize=9, loc='best')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=1000, bbox_inches='tight', format='pdf')
        print(f"Figure saved to: {save_path}")
    plt.show()


def plot_heatmaps(results: Dict, save_path: str = None):
    """Plot performance heatmaps (metric, loss, time) for classification or regression."""
    optimizer_name = results['optimizer']
    experiments = results['experiments']
    batch_sizes = results['batch_sizes']
    learning_rates = results['learning_rates']
    task_type = results.get('task_type', 'classification')

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'Performance Heatmaps: {optimizer_name.upper()}',
                 fontsize=16, fontweight='bold', y=1.02)

    # Metric (Accuracy or RMSE)
    metric_matrix = create_heatmap_matrix(experiments, batch_sizes, learning_rates, 'final_val_metric')
    metric_name = 'Accuracy' if task_type == 'classification' else 'RMSE'

    if task_type == 'classification':
        # For classification: higher accuracy is better (green)
        sns.heatmap(metric_matrix, annot=True, fmt='.3f', cmap='RdYlGn',
                    xticklabels=[f'{lr}' for lr in learning_rates],
                    yticklabels=[f'{bs}' for bs in batch_sizes],
                    ax=ax1, cbar_kws={'label': metric_name}, vmin=0, vmax=1)
    else:
        # For regression: lower RMSE is better (green)
        sns.heatmap(metric_matrix, annot=True, fmt='.3f', cmap='RdYlGn_r',
                    xticklabels=[f'{lr}' for lr in learning_rates],
                    yticklabels=[f'{bs}' for bs in batch_sizes],
                    ax=ax1, cbar_kws={'label': metric_name})
    ax1.set_xlabel('Learning Rate', fontsize=12)
    ax1.set_ylabel('Batch Size', fontsize=12)
    ax1.set_title(f'Final Validation {metric_name}', fontsize=13, fontweight='bold')

    # Loss
    loss_matrix = create_heatmap_matrix(experiments, batch_sizes, learning_rates, 'final_val_loss')
    loss_matrix_vis = np.clip(loss_matrix, 0, 5)
    sns.heatmap(loss_matrix_vis, annot=True, fmt='.3f', cmap='RdYlGn_r',
                xticklabels=[f'{lr}' for lr in learning_rates],
                yticklabels=[f'{bs}' for bs in batch_sizes],
                ax=ax2, cbar_kws={'label': 'Loss'}, vmin=0, vmax=5)
    ax2.set_xlabel('Learning Rate', fontsize=12)
    ax2.set_ylabel('Batch Size', fontsize=12)
    ax2.set_title('Final Validation Loss', fontsize=13, fontweight='bold')

    # Time
    time_matrix = create_heatmap_matrix(experiments, batch_sizes, learning_rates, 'total_time')
    sns.heatmap(time_matrix, annot=True, fmt='.1f', cmap='YlOrRd',
                xticklabels=[f'{lr}' for lr in learning_rates],
                yticklabels=[f'{bs}' for bs in batch_sizes],
                ax=ax3, cbar_kws={'label': 'Time (s)'})
    ax3.set_xlabel('Learning Rate', fontsize=12)
    ax3.set_ylabel('Batch Size', fontsize=12)
    ax3.set_title('Training Time', fontsize=13, fontweight='bold')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=1000, bbox_inches='tight', format='pdf')
        print(f"Figure saved to: {save_path}")
    plt.show()


def plot_all_optimizers_comparison(all_results: List[Dict], save_path: str = None):
    """Create comparison plot across all optimizers (supports classification and regression)."""
    task_type = all_results[0].get('task_type', 'classification') if all_results else 'classification'
    metric_name = 'Accuracy' if task_type == 'classification' else 'RMSE'

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Optimizer Comparison - Best Configurations',
                 fontsize=16, fontweight='bold')

    # Collect best experiments
    best_experiments = []
    for results in all_results:
        if task_type == 'classification':
            best_exp = max(results['experiments'], key=lambda x: x['final_val_metric'])
        else:  # regression - lower RMSE is better
            best_exp = min(results['experiments'], key=lambda x: x['final_val_metric'])
        best_exp['optimizer'] = results['optimizer']
        best_experiments.append(best_exp)

    # Metric convergence
    ax = axes[0, 0]
    for exp in best_experiments:
        opt_name = exp['optimizer']
        epochs = range(1, len(exp['history']['val_metric']) + 1)
        ax.plot(epochs, exp['history']['val_metric'], label=opt_name,
               color=get_optimizer_color(opt_name), linewidth=2.5,
               marker='o', markersize=3, markevery=2)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel(f'Validation {metric_name}', fontsize=11)
    ax.set_title(f'{metric_name} Convergence', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Loss convergence
    ax = axes[0, 1]
    for exp in best_experiments:
        opt_name = exp['optimizer']
        epochs = range(1, len(exp['history']['val_loss']) + 1)
        ax.plot(epochs, exp['history']['val_loss'], label=opt_name,
               color=get_optimizer_color(opt_name), linewidth=2.5,
               marker='s', markersize=3, markevery=2)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Validation Loss', fontsize=11)
    ax.set_title('Loss Convergence', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Final performance
    ax = axes[1, 0]
    optimizers = [exp['optimizer'] for exp in best_experiments]
    metrics = [exp['final_val_metric'] for exp in best_experiments]
    colors = [get_optimizer_color(opt) for opt in optimizers]

    bars = ax.bar(range(len(optimizers)), metrics, color=colors,
                 alpha=0.7, edgecolor='black')
    ax.set_xticks(range(len(optimizers)))
    ax.set_xticklabels(optimizers, fontsize=10)
    ax.set_ylabel(f'Validation {metric_name}', fontsize=11)
    ax.set_title('Final Performance', fontsize=12, fontweight='bold')

    margin = (max(metrics) - min(metrics)) * 0.1 if max(metrics) != min(metrics) else 0.1
    ax.set_ylim([min(metrics) - margin, max(metrics) + margin])

    for bar, metric in zip(bars, metrics):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height, f'{metric:.4f}',
               ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    # Training time
    ax = axes[1, 1]
    times = [exp['total_time'] for exp in best_experiments]

    bars = ax.bar(range(len(optimizers)), times, color=colors,
                 alpha=0.7, edgecolor='black')
    ax.set_xticks(range(len(optimizers)))
    ax.set_xticklabels(optimizers, fontsize=10)
    ax.set_ylabel('Training Time (s)', fontsize=11)
    ax.set_title('Training Time', fontsize=12, fontweight='bold')

    for bar, t in zip(bars, times):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height, f'{t:.1f}s',
               ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=1000, bbox_inches='tight', format='pdf')
        print(f"Figure saved to: {save_path}")
    plt.show()

    # Print summary
    print("\n" + "="*85)
    print("SUMMARY: Best Configuration for Each Optimizer")
    print("="*85)
    print(f"{'Optimizer':<15} {'Batch Size':<12} {'LR':<10} {'Val ' + metric_name:<12} {'Time (s)':<12}")
    print("-"*85)

    for exp in best_experiments:
        print(f"{exp['optimizer']:<15} {exp['batch_size']:<12} {exp['learning_rate']:<10.4f} "
              f"{exp['final_val_metric']:<12.4f} {exp['total_time']:<12.2f}")

    print("="*85)

    if task_type == 'classification':
        overall_best = max(best_experiments, key=lambda x: x['final_val_metric'])
    else:  # regression
        overall_best = min(best_experiments, key=lambda x: x['final_val_metric'])
    print(f"\nOVERALL BEST: {overall_best['optimizer'].upper()}")
    print(f"   Configuration: batch_size={overall_best['batch_size']}, lr={overall_best['learning_rate']}, l2_lambda={overall_best.get('l2_lambda', 'N/A')}")
    print(f"   Validation {metric_name}: {overall_best['final_val_metric']:.4f}")
    print("="*85 + "\n")


def print_optimizer_summary(results: Dict):
    """Print text summary of optimizer results (supports classification and regression)."""
    optimizer_name = results['optimizer']
    experiments = results['experiments']
    task_type = results.get('task_type', 'classification')
    metric_name = 'Accuracy' if task_type == 'classification' else 'RMSE'

    # Find best by metric (maximize accuracy, minimize RMSE)
    if task_type == 'classification':
        best_exp_metric = max(experiments, key=lambda x: x['final_val_metric'])
    else:
        best_exp_metric = min(experiments, key=lambda x: x['final_val_metric'])

    best_exp_loss = min(experiments, key=lambda x: x['final_val_loss'])

    # Count diverged experiments
    if task_type == 'classification':
        n_diverged = sum(1 for exp in experiments
                         if exp['final_val_loss'] >= 5.0 or exp['final_val_metric'] <= 0.5)
    else:
        n_diverged = sum(1 for exp in experiments
                         if exp['final_val_loss'] >= 5.0)

    print(f"\n{'='*70}")
    print(f"RESULTS FOR {optimizer_name.upper()}:")
    print(f"{'='*70}")
    print(f"\nBEST BY {metric_name.upper()}:")
    print(f"  Config: batch_size={best_exp_metric['batch_size']}, lr={best_exp_metric['learning_rate']}")
    print(f"  Final Val {metric_name}:  {best_exp_metric['final_val_metric']:.4f}")
    print(f"  Final Val Loss:      {best_exp_metric['final_val_loss']:.4f}")
    print(f"  Training Time:       {best_exp_metric['total_time']:.1f}s")

    if best_exp_metric != best_exp_loss:
        print("\nBEST BY LOSS:")
        print(f"  Config: batch_size={best_exp_loss['batch_size']}, lr={best_exp_loss['learning_rate']}")
        print(f"  Final Val {metric_name}:  {best_exp_loss['final_val_metric']:.4f}")
        print(f"  Final Val Loss:      {best_exp_loss['final_val_loss']:.4f}")
        print(f"  Training Time:       {best_exp_loss['total_time']:.1f}s")
    else:
        print(f"\n  (Same config is best for both {metric_name.lower()} and loss)")

    if n_diverged > 0:
        print(f"\n{n_diverged} configurations diverged (learning rate too high)")

    print(f"{'='*70}\n")
