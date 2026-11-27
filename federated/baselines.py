"""
Baseline Federated Aggregation Rules:
1. FedAvg (Standard averaging, no defense)
2. Trimmed Mean (Coordinate-wise trimmed mean)
3. Multi-Krum (Distance-based Byzantine defense, Blanchard et al., 2017)
"""
import torch
from typing import List, Tuple

def aggregate_fedavg(updates: List[torch.Tensor]) -> torch.Tensor:
    """Standard Federated Averaging: simple arithmetic mean of all updates."""
    return torch.stack(updates, dim=0).mean(dim=0)

def aggregate_trimmed_mean(updates: List[torch.Tensor], trim_ratio: float = 0.2) -> torch.Tensor:
    """Coordinate-wise Trimmed Mean aggregator."""
    K = len(updates)
    k_trim = int(K * trim_ratio)
    stacked = torch.stack(updates, dim=0)  # (K, D)
    
    if k_trim == 0 or 2 * k_trim >= K:
        return torch.median(stacked, dim=0).values
        
    sorted_vals, _ = torch.sort(stacked, dim=0)
    trimmed_mean = sorted_vals[k_trim:-k_trim].mean(dim=0)
    return trimmed_mean

def aggregate_krum(updates: List[torch.Tensor], num_byzantine: int, m_selected: int = 1) -> Tuple[torch.Tensor, List[int]]:
    """
    Multi-Krum Aggregator (Blanchard et al., 2017).
    Calculates pairwise Euclidean distances, scores each client by the sum of distances
    to its (K - num_byzantine - 2) nearest neighbors, and averages the top m_selected candidates.
    """
    K = len(updates)
    stacked = torch.stack(updates, dim=0)  # (K, D)
    
    # Pairwise squared Euclidean distances
    diff = stacked.unsqueeze(1) - stacked.unsqueeze(0)  # (K, K, D)
    dist_matrix = torch.sum(diff ** 2, dim=-1)  # (K, K)
    
    # Number of nearest neighbors to sum over: K - f - 2 (at least 1)
    k_neighbors = max(1, K - num_byzantine - 2)
    
    scores = []
    for i in range(K):
        dists = dist_matrix[i].clone()
        # Exclude self-distance
        dists[i] = float('inf')
        top_k_dists, _ = torch.topk(dists, k=min(k_neighbors, K - 1), largest=False)
        scores.append(top_k_dists.sum().item())
        
    sorted_indices = sorted(range(K), key=lambda i: scores[i])
    selected_indices = sorted_indices[:max(1, min(m_selected, K))]
    
    selected_updates = [updates[i] for i in selected_indices]
    aggregated = torch.stack(selected_updates, dim=0).mean(dim=0)
    return aggregated, selected_indices
