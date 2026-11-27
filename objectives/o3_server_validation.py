"""
Objective 3: Server-Side Validation Loss
Formula: Loss on a small server-held dataset D_val
Measures whether an update actually hurts the model, catching data poisoning.
Paper: Hartmann et al., MOFL/D (FL@FM-NeurIPS 2023), Sec. 3.2.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from typing import List
from models.har_net import HARClassifier

def compute_o3_server_validation_loss(
    global_model: HARClassifier,
    flat_updates: List[torch.Tensor],
    val_loader: DataLoader,
    server_lr: float = 1.0,
    criterion: nn.Module = None,
    device: torch.device = None
) -> np.ndarray:
    """
    Evaluates the server validation loss if client update Δ_i is tentatively applied:
        θ_tentative = θ_global - server_lr * Δ_i
        O_3(i) = Loss(θ_tentative; D_val)
    
    Returns:
        o3_values: 1D np.ndarray of shape (K,), where lower values mean the update improves/maintains accuracy.
    """
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    if device is None:
        device = next(global_model.parameters()).device

    original_params = global_model.get_flat_params().clone()
    o3_list = []

    global_model.eval()
    with torch.no_grad():
        for delta_i in flat_updates:
            # Apply tentative update: θ_tentative = θ - server_lr * Δ
            tentative_params = original_params - server_lr * delta_i
            global_model.set_flat_params(tentative_params)
            
            total_loss = 0.0
            total_samples = 0
            
            for X_val, y_val in val_loader:
                X_val, y_val = X_val.to(device), y_val.to(device)
                logits = global_model(X_val)
                loss = criterion(logits, y_val)
                total_loss += loss.item() * len(y_val)
                total_samples += len(y_val)
                
            avg_loss = total_loss / max(1, total_samples)
            o3_list.append(avg_loss)

    # Restore original global model parameters
    global_model.set_flat_params(original_params)
    return np.array(o3_list, dtype=np.float64)
