"""
Objective 1: Descent-Direction Misalignment
Formula: ||d||^2 - <Δ_i, d>
where d is obtained from the Min-Norm Quadratic Program (QP) computed on trimmed-mean-filtered clients.
Paper: Yang et al., Federated Multi-Objective Learning (NeurIPS 2023), Step 6 of Alg. 1 and Lemma 2.
"""
import torch
import numpy as np
from scipy.optimize import minimize
from typing import List, Tuple, Dict

def solve_min_norm_qp(updates: List[torch.Tensor]) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Solves the Minimum-Norm Quadratic Program:
        min_{λ in Δ} || sum_{j=1}^m λ_j g_j ||^2 = min_{λ in Δ} λ^T (G^T G) λ
        s.t. sum(λ) = 1, λ_j >= 0
    Returns:
        d: The common descent direction vector (torch.Tensor).
        lambdas: The optimal simplex weights (np.ndarray).
    """
    m = len(updates)
    if m == 1:
        return updates[0], np.array([1.0])
    
    # Stack updates into matrix G: (D, m)
    # Compute Gram matrix M = G^T G: (m, m)
    G = torch.stack(updates, dim=1)  # (D, m)
    M = (G.T @ G).cpu().numpy().astype(np.float64)
    
    # Regularization for numerical stability
    M = M + np.eye(m) * 1e-8

    def objective(lam):
        return 0.5 * lam.T @ M @ lam

    def jacobian(lam):
        return M @ lam

    # Bounds: λ_j in [0, 1]
    bounds = [(0.0, 1.0) for _ in range(m)]
    
    # Constraint: sum(λ_j) = 1
    constraints = {'type': 'eq', 'fun': lambda lam: np.sum(lam) - 1.0, 'jac': lambda lam: np.ones(m)}
    
    # Initial guess: uniform weights
    init_lam = np.ones(m) / m
    
    res = minimize(objective, init_lam, jac=jacobian, bounds=bounds, constraints=constraints, method='SLSQP')
    
    opt_lam = res.x
    opt_lam = np.clip(opt_lam, 0.0, 1.0)
    opt_lam = opt_lam / np.sum(opt_lam)
    
    lam_tensor = torch.tensor(opt_lam, dtype=updates[0].dtype, device=updates[0].device)
    d = G @ lam_tensor
    return d, opt_lam

def filter_by_trimmed_mean(updates: List[torch.Tensor], trim_ratio: float = 0.2) -> List[torch.Tensor]:
    """
    Pre-filters client updates using coordinate-wise trimmed mean / Euclidean distance to trimmed centroid.
    Ensures the reference QP direction d is not corrupted by extreme Byzantine updates.
    """
    K = len(updates)
    if K <= 3 or trim_ratio <= 0.0:
        return updates

    stacked = torch.stack(updates, dim=0)  # (K, D)
    
    # Coordinate-wise trimmed mean as robust reference centroid
    k_trim = int(K * trim_ratio)
    if k_trim > 0 and 2 * k_trim < K:
        sorted_vals, _ = torch.sort(stacked, dim=0)
        trimmed_centroid = sorted_vals[k_trim:-k_trim].mean(dim=0)
    else:
        trimmed_centroid = torch.median(stacked, dim=0).values

    # Compute Euclidean distance of each update to trimmed centroid
    dists = torch.norm(stacked - trimmed_centroid.unsqueeze(0), dim=1)
    
    # Keep the top (1 - trim_ratio) closest updates to the robust centroid
    keep_count = max(2, K - k_trim)
    _, keep_indices = torch.topk(dists, k=keep_count, largest=False)
    
    return [updates[idx] for idx in keep_indices.tolist()]

def compute_o1_descent_misalignment(updates: List[torch.Tensor], trim_ratio: float = 0.2) -> Tuple[np.ndarray, torch.Tensor]:
    """
    Computes Objective 1 for each client update Δ_i:
        O_1(i) = ||d||^2 - <Δ_i, d>
    where d is from min-norm QP on trimmed-mean-filtered clients.
    
    Returns:
        o1_values: 1D np.ndarray of shape (K,), where lower values mean better alignment.
        d: The common descent direction vector.
    """
    # 1. Filter updates using trimmed-mean
    filtered_updates = filter_by_trimmed_mean(updates, trim_ratio=trim_ratio)
    
    # 2. Solve Min-Norm QP on filtered updates to get d
    d, _ = solve_min_norm_qp(filtered_updates)
    
    # 3. Evaluate alignment deficit for every client i
    norm_d_sq = torch.dot(d, d).item()
    
    o1_list = []
    for delta_i in updates:
        inner_prod = torch.dot(delta_i, d).item()
        val = norm_d_sq - inner_prod
        o1_list.append(val)
        
    return np.array(o1_list, dtype=np.float64), d
