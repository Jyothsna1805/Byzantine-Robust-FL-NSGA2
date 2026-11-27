"""
Plotting and Visualization module for BTP Project.
Generates:
1. Convergence curves (Accuracy & Loss comparison across defense methods)
2. 3D Pareto Front scatter plot for O1, O2, O3
3. Byzantine detection rates
4. Final Confusion Matrix
"""
import matplotlib.pyplot as plt
import numpy as np
import os
from typing import Dict, List, Any
from .metrics import ACTIVITY_NAMES

def setup_plot_style():
    plt.rcParams.update({
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 11,
        'figure.titlesize': 14
    })

def plot_convergence_curves(results: Dict[str, Dict[str, List[float]]], save_path: str):
    setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    styles = {
        'fedavg': {'label': 'FedAvg (No Defense)', 'color': '#d9534f', 'linestyle': '--', 'marker': 'o'},
        'trimmed_mean': {'label': 'Trimmed Mean', 'color': '#f0ad4e', 'linestyle': '-.', 'marker': '^'},
        'krum': {'label': 'Multi-Krum', 'color': '#5bc0de', 'linestyle': ':', 'marker': 's'},
        'nsga2': {'label': 'Proposed NSGA-II (O1+O2+O3)', 'color': '#2e6da4', 'linestyle': '-', 'marker': 'D'}
    }

    for method, hist in results.items():
        style = styles.get(method, {'label': method, 'color': 'black', 'linestyle': '-', 'marker': 'o'})
        rounds = hist['round']
        acc = [a * 100 for a in hist['test_acc']]
        loss = hist['test_loss']

        ax1.plot(rounds, acc, label=style['label'], color=style['color'],
                 linestyle=style['linestyle'], marker=style['marker'], markersize=4, linewidth=2)
        ax2.plot(rounds, loss, label=style['label'], color=style['color'],
                 linestyle=style['linestyle'], marker=style['marker'], markersize=4, linewidth=2)

    ax1.set_title("Global Test Accuracy vs. Communication Rounds")
    ax1.set_xlabel("Communication Round")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(loc='lower right')

    ax2.set_title("Global Test Loss vs. Communication Rounds")
    ax2.set_xlabel("Communication Round")
    ax2.set_ylabel("Cross-Entropy Loss")
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(loc='upper right')

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Convergence curves saved to {save_path}")

def plot_pareto_front_3d(
    obj_matrix: np.ndarray,
    fronts: List[List[int]],
    selected_indices: List[int],
    byzantine_indices: List[int],
    save_path: str
):
    setup_plot_style()
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    O1 = obj_matrix[:, 0]
    O2 = obj_matrix[:, 1]
    O3 = obj_matrix[:, 2]

    # Plot benign clients
    for i in range(len(obj_matrix)):
        if i in byzantine_indices:
            continue
        marker = 'o'
        color = 'green' if i in selected_indices else 'gray'
        label = 'Benign (Selected)' if i in selected_indices else 'Benign (Dominated)'
        ax.scatter(O1[i], O2[i], O3[i], c=color, marker=marker, s=80, alpha=0.8)

    # Plot Byzantine clients
    for i in byzantine_indices:
        ax.scatter(O1[i], O2[i], O3[i], c='red', marker='X', s=130, label='Byzantine / Malicious', alpha=0.9)

    ax.set_xlabel("O1: Descent Misalignment")
    ax.set_ylabel("O2: Cosine Dissimilarity")
    ax.set_zlabel("O3: Server Validation Loss")
    ax.set_title("NSGA-II Objective Space (O1 x O2 x O3) & Byzantine Isolation")

    # Legend handles without duplicates
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc='upper left')

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"3D Pareto Front plot saved to {save_path}")

def plot_confusion_matrix(conf_matrix: np.ndarray, save_path: str):
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(8, 7))

    cax = ax.matshow(conf_matrix, cmap='Blues')
    fig.colorbar(cax)

    ax.set_xticks(range(len(ACTIVITY_NAMES)))
    ax.set_yticks(range(len(ACTIVITY_NAMES)))
    ax.set_xticklabels(ACTIVITY_NAMES, rotation=45, ha='left')
    ax.set_yticklabels(ACTIVITY_NAMES)

    # Annotate counts
    for i in range(len(ACTIVITY_NAMES)):
        for j in range(len(ACTIVITY_NAMES)):
            ax.text(j, i, str(conf_matrix[i, j]),
                    ha='center', va='center',
                    color='white' if conf_matrix[i, j] > conf_matrix.max() / 2 else 'black')

    ax.set_xlabel('Predicted Activity Class')
    ax.set_ylabel('True Activity Class')
    ax.set_title('Final Confusion Matrix (Proposed NSGA-II Defense)')

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Confusion matrix saved to {save_path}")
