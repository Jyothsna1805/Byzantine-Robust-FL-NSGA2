"""
Federated Client representing an edge smartphone node.
Supports local training and Byzantine attack simulation.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Tuple

from models.har_net import HARClassifier
from .attacks import apply_gradient_attack

class FLClient:
    def __init__(
        self,
        client_id: int,
        data_loader: DataLoader,
        is_byzantine: bool = False,
        attack_type: str = "label_flipping",
        scaling_factor: float = 5.0,
        noise_std: float = 0.5,
        device: torch.device = None
    ):
        self.client_id = client_id
        self.data_loader = data_loader
        self.is_byzantine = is_byzantine
        self.attack_type = attack_type
        self.scaling_factor = scaling_factor
        self.noise_std = noise_std
        self.device = device if device is not None else torch.device("cpu")

    def local_train(
        self,
        global_model: HARClassifier,
        local_epochs: int = 2,
        local_lr: float = 0.01
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], int]:
        """
        Executes local on-device training.
        Returns:
            flat_update: Flattened parameter update (θ_initial - θ_final).
            layer_updates: Layer-by-layer update tensors.
            num_samples: Number of training samples on this client.
        """
        # Create local copy of the model
        local_model = HARClassifier(
            input_dim=global_model.fc1.in_features,
            hidden_dim1=global_model.fc1.out_features,
            hidden_dim2=global_model.fc2.out_features,
            num_classes=global_model.out.out_features
        ).to(self.device)
        
        initial_params = global_model.get_flat_params().clone()
        local_model.set_flat_params(initial_params)
        local_model.train()

        optimizer = optim.Adam(local_model.parameters(), lr=local_lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()

        total_samples = 0
        for epoch in range(local_epochs):
            for X_batch, y_batch in self.data_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                
                # If Byzantine and label_flipping, poison the training labels
                if self.is_byzantine and self.attack_type == "label_flipping":
                    # Flip classes: 0 <-> 3, 1 <-> 4, 2 <-> 5 (walking <-> sitting/standing)
                    y_batch = (y_batch + 3) % 6

                optimizer.zero_grad()
                logits = local_model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimizer.step()
                
                if epoch == 0:
                    total_samples += len(y_batch)

        final_params = local_model.get_flat_params()
        # Update is: Δ_i = initial - final (descent step)
        flat_update = initial_params - final_params

        # Layer-wise update
        initial_layers = global_model.get_layer_params()
        final_layers = local_model.get_layer_params()
        layer_updates = {name: initial_layers[name] - final_layers[name] for name in initial_layers}

        # Apply gradient-level attack if Byzantine and not purely label_flipping
        if self.is_byzantine and self.attack_type != "label_flipping":
            flat_update, layer_updates = apply_gradient_attack(
                flat_update,
                layer_updates,
                attack_type=self.attack_type,
                scaling_factor=self.scaling_factor,
                noise_std=self.noise_std
            )

        return flat_update, layer_updates, total_samples
