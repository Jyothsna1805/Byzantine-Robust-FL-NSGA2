"""
PyTorch Neural Network Classifier for UCI HAR features.
Designed for edge smartphones in federated learning.
"""
import torch
import torch.nn as nn
from typing import Dict, List

class HARClassifier(nn.Module):
    def __init__(self, input_dim: int = 561, hidden_dim1: int = 128, hidden_dim2: int = 64, num_classes: int = 6, dropout: float = 0.2):
        super(HARClassifier, self).__init__()
        
        self.fc1 = nn.Linear(input_dim, hidden_dim1)
        self.bn1 = nn.BatchNorm1d(hidden_dim1)
        self.act1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)
        
        self.fc2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.bn2 = nn.BatchNorm1d(hidden_dim2)
        self.act2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)
        
        self.out = nn.Linear(hidden_dim2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Handle batch size 1 for batchnorm if eval mode
        if x.shape[0] == 1 and self.training:
            self.eval()
            out = self._forward_layers(x)
            self.train()
            return out
        return self._forward_layers(x)

    def _forward_layers(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.act1(self.bn1(self.fc1(x))))
        x = self.drop2(self.act2(self.bn2(self.fc2(x))))
        return self.out(x)

    def get_flat_params(self) -> torch.Tensor:
        """Returns all model parameters flattened into a single 1D tensor."""
        return torch.cat([p.detach().flatten() for p in self.parameters()])

    def set_flat_params(self, flat_params: torch.Tensor):
        """Loads parameters from a single flattened 1D tensor."""
        offset = 0
        for p in self.parameters():
            numel = p.numel()
            p.data.copy_(flat_params[offset:offset + numel].view_as(p))
            offset += numel

    def get_layer_params(self) -> Dict[str, torch.Tensor]:
        """Returns parameters grouped layer-by-layer (weights & biases grouped or named)."""
        return {name: p.detach().clone() for name, p in self.named_parameters()}
