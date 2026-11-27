"""
Byzantine Attacks Suite for Federated Learning.
Simulates malicious smartphones attempting data or model poisoning.
"""
import torch
from typing import Dict, Tuple

def apply_gradient_attack(
    flat_update: torch.Tensor,
    layer_update: Dict[str, torch.Tensor],
    attack_type: str = "sign_inversion",
    scaling_factor: float = 5.0,
    noise_std: float = 0.5
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Applies gradient/update-level Byzantine attacks.
    """
    if attack_type == "sign_inversion":
        # Invert direction to push global model into ascent
        attacked_flat = -scaling_factor * flat_update
        attacked_layers = {k: -scaling_factor * v for k, v in layer_update.items()}

    elif attack_type == "gaussian_noise":
        # Add high-variance random noise
        noise = torch.randn_like(flat_update) * noise_std
        attacked_flat = flat_update + noise
        attacked_layers = {k: v + torch.randn_like(v) * noise_std for k, v in layer_update.items()}

    elif attack_type == "scaling":
        # Scale update to dominate weighted average in FedAvg
        attacked_flat = flat_update * scaling_factor
        attacked_layers = {k: v * scaling_factor for k, v in layer_update.items()}

    elif attack_type == "zero_update":
        # Free-rider / zero update
        attacked_flat = torch.zeros_like(flat_update)
        attacked_layers = {k: torch.zeros_like(v) for k, v in layer_update.items()}

    else:
        # Default / label_flipping (handled at dataset level)
        attacked_flat = flat_update
        attacked_layers = layer_update

    return attacked_flat, attacked_layers
