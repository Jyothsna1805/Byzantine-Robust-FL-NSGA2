"""
Configuration file for Byzantine-Robust Federated Learning on UCI HAR using NSGA-II.
"""
from dataclasses import dataclass
import os

@dataclass
class FLConfig:
    # Random seed
    seed: int = 42

    # Paths
    dataset_dir: str = os.path.join(os.path.dirname(__file__), "UCI HAR Dataset")
    cache_path: str = os.path.join(os.path.dirname(__file__), "data_cache", "uci_har_all.npz")
    output_dir: str = os.path.join(os.path.dirname(__file__), "results")

    # Federated Learning Parameters
    num_rounds: int = 20
    clients_per_round: int = 10
    total_train_clients: int = 20
    val_subjects_count: int = 2
    local_epochs: int = 3
    local_batch_size: int = 32
    local_lr: float = 0.003
    server_lr: float = 1.0

    # Model architecture
    input_dim: int = 561
    hidden_dim1: int = 128
    hidden_dim2: int = 64
    num_classes: int = 6
    dropout: float = 0.2

    # Objective 1 (O1) Parameters - Min-Norm QP
    o1_trim_ratio: float = 0.2
    baseline_trim_ratio: float = 0.3  # Trimmed Mean baseline: trim >= Byzantine fraction

    # Objective 2 (O2) Parameters - Top-R Layer-wise Cosine Dissimilarity
    o2_top_r: float = 0.3  # Top 30% magnitude parameters per layer

    # Objective 3 (O3) Parameters - Server Validation Loss
    server_val_sample_size: int = 200

    # Attack Parameters
    byzantine_ratio: float = 0.3  # 30% malicious clients
    attack_type: str = "label_flipping"  # 'label_flipping', 'sign_inversion', 'gaussian_noise', 'scaling'
    scaling_factor: float = 5.0
    noise_std: float = 0.5
