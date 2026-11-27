"""
Objectives module exports:
O1: Descent-direction misalignment (Yang et al., NeurIPS 2023)
O2: Cosine dissimilarity with Top-R (Hartmann et al., ACM TOMPECS 2025)
O3: Server validation loss (Hartmann et al., FL@FM-NeurIPS 2023)
"""
import numpy as np
import torch
from torch.utils.data import DataLoader
from typing import List, Dict, Tuple

from .o1_descent_misalignment import compute_o1_descent_misalignment, solve_min_norm_qp
from .o2_cosine_dissimilarity import compute_o2_cosine_dissimilarity
from .o3_server_validation import compute_o3_server_validation_loss
from models.har_net import HARClassifier

def evaluate_all_objectives(
    global_model: HARClassifier,
    flat_updates: List[torch.Tensor],
    layer_updates: List[Dict[str, torch.Tensor]],
    val_loader: DataLoader,
    trim_ratio: float = 0.2,
    top_r: float = 0.3,
    server_lr: float = 1.0
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Evaluates O1, O2, and O3 for all client updates.
    
    Returns:
        objective_matrix: (K, 3) np.ndarray where column 0 is O1, column 1 is O2, column 2 is O3.
        objective_dict: Dictionary with 'O1', 'O2', 'O3' arrays.
    """
    # 1. Objective 1: Descent-Direction Misalignment
    o1_vals, d_star = compute_o1_descent_misalignment(flat_updates, trim_ratio=trim_ratio)
    
    # 2. Objective 2: Cosine Dissimilarity (Top-R Layer-wise)
    o2_vals = compute_o2_cosine_dissimilarity(layer_updates, top_r=top_r)
    
    # 3. Objective 3: Server Validation Loss
    o3_vals = compute_o3_server_validation_loss(global_model, flat_updates, val_loader, server_lr=server_lr)
    
    obj_matrix = np.column_stack([o1_vals, o2_vals, o3_vals])
    obj_dict = {
        'O1': o1_vals,
        'O2': o2_vals,
        'O3': o3_vals,
        'd_star': d_star
    }
    return obj_matrix, obj_dict
