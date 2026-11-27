"""
Main Comparative Simulation Script for BTP Project:
Benchmarks Proposed NSGA-II defense against FedAvg, Trimmed Mean, and Multi-Krum
under Byzantine attacks (Label Flipping, Sign Inversion, Gaussian Noise, etc.)
on the UCI HAR Dataset.
"""
import os
import time
import json
import torch
import numpy as np

from config import FLConfig
from data.dataset_loader import HARFederatedData
from federated.server import FLServer
from evaluation.metrics import compute_detailed_metrics
from evaluation.plots import plot_convergence_curves, plot_pareto_front_3d, plot_confusion_matrix

def run_experiment(
    num_rounds: int = 20,
    attack_type: str = "label_flipping",
    byzantine_ratio: float = 0.3,
    clients_per_round: int = 10,
    output_dir: str = "results"
):
    print("=" * 75)
    print(" BTP EXPERIMENT: BYZANTINE-ROBUST FEDERATED LEARNING WITH NSGA-II")
    print(f" Dataset: UCI HAR (30 Mobile Edge Clients) | Domain: Mobile Edge AI")
    print(f" Attack: {attack_type} | Byzantine Ratio: {byzantine_ratio * 100:.0f}%")
    print(f" Rounds: {num_rounds} | Clients per round: {clients_per_round}")
    print("=" * 75)

    os.makedirs(output_dir, exist_ok=True)
    cfg = FLConfig(
        num_rounds=num_rounds,
        attack_type=attack_type,
        byzantine_ratio=byzantine_ratio,
        clients_per_round=clients_per_round,
        output_dir=output_dir
    )

    # Load data once
    fed_data = HARFederatedData(
        dataset_dir=cfg.dataset_dir,
        cache_path=cfg.cache_path,
        total_train_clients=cfg.total_train_clients,
        val_subjects_count=cfg.val_subjects_count,
        seed=cfg.seed
    )

    methods = ["fedavg", "trimmed_mean", "krum", "nsga2"]
    method_names = {
        "fedavg": "FedAvg (No Defense)",
        "trimmed_mean": "Trimmed Mean",
        "krum": "Multi-Krum",
        "nsga2": "Proposed NSGA-II (O1+O2+O3)"
    }

    all_histories = {}
    summary_table = []
    last_nsga2_round_info = None

    for method in methods:
        print(f"\n---> Running Simulation for Method: {method_names[method]} ...")
        t0 = time.time()

        # Seed torch and numpy for identical initializations across methods
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        server = FLServer(
            config=cfg,
            federated_data=fed_data,
            defense_method=method,
            attack_type=attack_type,
            byzantine_ratio=byzantine_ratio
        )

        for r in range(1, num_rounds + 1):
            round_info = server.run_round(r)
            if method == "nsga2":
                last_nsga2_round_info = round_info

            if r % 5 == 0 or r == 1 or r == num_rounds:
                byz_list = round_info.get('byz_indices', [])
                selected = round_info.get('selected_clients', [])
                caught = [f"Client {idx}" for idx in byz_list if idx not in selected]
                
                if method == "fedavg":
                    status_str = f"No defense (Accepted Attackers: {[f'Client {i}' for i in byz_list]})"
                elif caught:
                    status_str = f"Blocked Attackers: {caught}"
                else:
                    status_str = "No attackers detected"

                print(f"  [Round {r:02d}/{num_rounds:02d}] "
                      f"Test Acc: {round_info['test_acc'] * 100:6.2f}% | "
                      f"Test Loss: {round_info['test_loss']:6.4f} | "
                      f"{status_str}")

        elapsed = time.time() - t0
        all_histories[method] = server.history

        # Detailed final metrics
        detailed = compute_detailed_metrics(server.global_model, server.test_loader)
        final_acc = detailed['accuracy'] * 100
        final_f1 = detailed['macro_f1'] * 100
        avg_byz_det = np.mean(server.history['byzantine_detected']) * 100

        summary_table.append({
            'Method': method_names[method],
            'Final Accuracy (%)': f"{final_acc:.2f}%",
            'Macro F1 (%)': f"{final_f1:.2f}%",
            'Avg Byzantine Detection (%)': f"{avg_byz_det:.1f}%",
            'Time (s)': f"{elapsed:.1f}s"
        })

        if method == "nsga2":
            # Save confusion matrix for proposed method
            cm_path = os.path.join(output_dir, f"confusion_matrix_{attack_type}.png")
            plot_confusion_matrix(detailed['confusion_matrix'], cm_path)

    # Plot convergence curves
    curves_path = os.path.join(output_dir, f"convergence_curves_{attack_type}.png")
    plot_convergence_curves(all_histories, curves_path)

    # Plot 3D Pareto Front from the last NSGA-II round
    if last_nsga2_round_info and last_nsga2_round_info['obj_matrix'] is not None:
        obj_matrix = last_nsga2_round_info['obj_matrix']
        fronts = last_nsga2_round_info['fronts']
        selected = last_nsga2_round_info['selected_clients']
        byz_indices = last_nsga2_round_info.get('byz_indices', [])

        pareto_path = os.path.join(output_dir, f"pareto_front_3d_{attack_type}.png")
        plot_pareto_front_3d(obj_matrix, fronts, selected, byz_indices, pareto_path)

    # Print Summary Table
    print("\n" + "=" * 80)
    print(f" FINAL BENCHMARK RESULTS (Attack: {attack_type}, Byzantine Ratio: {byzantine_ratio * 100:.0f}%)")
    print("=" * 80)
    print(f"{'Method':<32} | {'Final Acc':<12} | {'Macro F1':<10} | {'Byz Detection':<15} | {'Runtime'}")
    print("-" * 80)
    for row in summary_table:
        print(f"{row['Method']:<32} | {row['Final Accuracy (%)']:<12} | {row['Macro F1 (%)']:<10} | {row['Avg Byzantine Detection (%)']:<15} | {row['Time (s)']}")
    print("=" * 80)

    # Save summary to JSON
    summary_file = os.path.join(output_dir, f"benchmark_{attack_type}.json")
    with open(summary_file, "w") as f:
        json.dump(summary_table, f, indent=4)
    print(f"\nAll benchmark results and plots saved in directory: '{output_dir}'")
    return summary_table

if __name__ == "__main__":
    run_experiment(num_rounds=15, attack_type="label_flipping", byzantine_ratio=0.3)
