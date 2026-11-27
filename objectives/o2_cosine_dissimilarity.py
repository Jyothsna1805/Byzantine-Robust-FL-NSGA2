"""
Objective 2: Cosine Dissimilarity with Top-R Filtering
Formula: 1 - mean layer-wise cossim(topR(Δ_i), topR(Δ_ref))
Measures how differently a client's update points compared with the others.
Paper: Hartmann et al., FedPref (ACM TOMPECS 2025), Eq. 3.
"""
import torch
import numpy as np
from typing import List, Dict

def apply_top_r_mask(param_tensor: torch.Tensor, top_r: float = 0.3) -> torch.Tensor:
    """
    Retains only the top R% highest-magnitude elements in param_tensor, setting others to 0.
    """
    flat = param_tensor.detach().flatten()
    if len(flat) == 0:
        return flat
    
    k = max(1, int(len(flat) * top_r))
    # Threshold based on absolute values
    threshold = torch.topk(torch.abs(flat), k=k).values[-1]
    mask = (torch.abs(flat) >= threshold)
    return flat * mask

def compute_layerwise_reference(layer_updates_list: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Computes coordinate-wise trimmed mean or median layer-by-layer across clients to serve as reference Δ_ref.
    """
    layer_names = list(layer_updates_list[0].keys())
    ref_dict = {}
    
    for name in layer_names:
        # Stack layers across all clients: (K, *param_shape)
        stacked = torch.stack([client_dict[name] for client_dict in layer_updates_list], dim=0)
        # Median across clients for robust reference
        ref_dict[name] = torch.median(stacked, dim=0).values
        
    return ref_dict

def compute_o2_cosine_dissimilarity(layer_updates_list: List[Dict[str, torch.Tensor]], top_r: float = 0.3) -> np.ndarray:
    """
    Computes Objective 2 for each client:
        O_2(i) = 1 - (1 / L) sum_{l=1}^L cossim( topR(Δ_i^(l)), topR(Δ_ref^(l)) )
    
    Returns:
        o2_values: 1D np.ndarray of shape (K,), where lower values mean higher directional consensus.
    """
    K = len(layer_updates_list)
    ref_dict = compute_layerwise_reference(layer_updates_list)
    layer_names = list(ref_dict.keys())
    L = len(layer_names)
    
    # Pre-compute top-R masked reference layers
    ref_top_r = {}
    for name in layer_names:
        ref_top_r[name] = apply_top_r_mask(ref_dict[name], top_r=top_r)
        
    o2_list = []
    eps = 1e-8
    
    for i in range(K):
        layer_sims = []
        for name in layer_names:
            client_top_r = apply_top_r_mask(layer_updates_list[i][name], top_r=top_r)
            ref_vec = ref_top_r[name]
            
            norm_c = torch.norm(client_top_r)
            norm_r = torch.norm(ref_vec)
            
            if norm_c < eps or norm_r < eps:
                sim = 0.0
            else:
                sim = torch.dot(client_top_r, ref_vec).item() / ((norm_c * norm_r).item() + eps)
                # Clip to [-1, 1]
                sim = max(-1.0, min(1.0, sim))
            
            layer_sims.append(sim)
            
        mean_sim = float(np.mean(layer_sims))
        dissimilarity = 1.0 - mean_sim
        o2_list.append(dissimilarity)
        
    return np.array(o2_list, dtype=np.float64)
