"""
NSGA-II Engine: Non-dominated Sorting Genetic Algorithm II
Implements Fast Non-Dominated Sorting with Deb's Constrained Domination Principle,
Crowding Distance Assignment, and Pareto-Optimal Client Selection / Aggregation.
References:
  - Deb et al., IEEE Transactions on Evolutionary Computation, 2002 (Sec. IV: Constraint Handling).
  - Hartmann et al., MOFL/D (FL@FM-NeurIPS 2023), Sec. 3.2 (Validation loss safety barrier).
"""
import numpy as np
import torch
from typing import List, Tuple, Dict, Optional

def compute_constraint_violations(objective_values: np.ndarray) -> np.ndarray:
    """
    Computes constraint violations based on validation loss safety threshold (O3)
    and descent-direction divergence threshold (O1).
    Ensures that poisoned updates with loss explosion or extreme gradient ascent
    are treated as infeasible solutions under Deb's Constrained Domination.
    """
    N = len(objective_values)
    cv = np.zeros(N, dtype=np.float64)

    # 1. Validation Loss Constraint (O3)
    # Any update with O3 exceeding 2.0x the median validation loss is marked infeasible
    o3_vals = objective_values[:, 2]
    med_o3 = np.median(o3_vals)
    tau_o3 = max(0.5, med_o3 * 2.0)
    cv_o3 = np.maximum(0.0, o3_vals - tau_o3)

    # 2. Descent Alignment Constraint (O1)
    # Any update with severe misalignment (O1 > 1.0 or 3.0x median) is marked infeasible
    o1_vals = objective_values[:, 0]
    med_o1 = np.median(o1_vals)
    tau_o1 = max(0.5, med_o1 * 3.0) if med_o1 > 0 else 0.5
    cv_o1 = np.maximum(0.0, o1_vals - tau_o1)

    cv = cv_o3 + cv_o1
    return cv

def fast_non_dominated_sort(
    objective_values: np.ndarray,
    constraint_violations: Optional[np.ndarray] = None
) -> List[List[int]]:
    """
    Performs fast non-dominated sorting on an objective matrix of shape (N, M).
    Supports Deb's Constrained Domination Principle:
      1. A feasible solution (CV=0) constrained-dominates an infeasible solution (CV>0).
      2. Between two infeasible solutions, the one with smaller CV dominates.
      3. Between two feasible solutions, standard Pareto dominance applies.
    """
    N = len(objective_values)
    domination_counts = np.zeros(N, dtype=int)
    dominated_solutions = [[] for _ in range(N)]
    fronts = [[]]

    for p in range(N):
        for q in range(p + 1, N):
            p_obj = objective_values[p]
            q_obj = objective_values[q]

            if constraint_violations is not None:
                cv_p = constraint_violations[p]
                cv_q = constraint_violations[q]

                if cv_p == 0 and cv_q > 0:
                    p_dom_q = True
                    q_dom_p = False
                elif cv_p > 0 and cv_q == 0:
                    p_dom_q = False
                    q_dom_p = True
                elif cv_p > 0 and cv_q > 0:
                    p_dom_q = (cv_p < cv_q)
                    q_dom_p = (cv_q < cv_p)
                else:
                    # Both feasible -> standard Pareto dominance
                    p_dom_q = np.all(p_obj <= q_obj) and np.any(p_obj < q_obj)
                    q_dom_p = np.all(q_obj <= p_obj) and np.any(q_obj < p_obj)
            else:
                p_dom_q = np.all(p_obj <= q_obj) and np.any(p_obj < q_obj)
                q_dom_p = np.all(q_obj <= p_obj) and np.any(q_obj < p_obj)

            if p_dom_q:
                dominated_solutions[p].append(q)
                domination_counts[q] += 1
            elif q_dom_p:
                dominated_solutions[q].append(p)
                domination_counts[p] += 1

        if domination_counts[p] == 0:
            fronts[0].append(p)

    current_front_idx = 0
    while len(fronts[current_front_idx]) > 0:
        next_front = []
        for p in fronts[current_front_idx]:
            for q in dominated_solutions[p]:
                domination_counts[q] -= 1
                if domination_counts[q] == 0:
                    next_front.append(q)
        current_front_idx += 1
        fronts.append(next_front)

    if len(fronts[-1]) == 0:
        fronts.pop()

    return fronts

def compute_crowding_distance(objective_values: np.ndarray, front: List[int]) -> Dict[int, float]:
    """
    Computes the crowding distance for each solution in a specific front.
    """
    l = len(front)
    if l == 0:
        return {}
    if l <= 2:
        return {idx: float('inf') for idx in front}

    distances = {idx: 0.0 for idx in front}
    M = objective_values.shape[1]

    for m in range(M):
        sorted_front = sorted(front, key=lambda idx: objective_values[idx, m])
        distances[sorted_front[0]] = float('inf')
        distances[sorted_front[-1]] = float('inf')

        obj_min = objective_values[sorted_front[0], m]
        obj_max = objective_values[sorted_front[-1], m]
        obj_range = obj_max - obj_min

        if obj_range < 1e-12:
            continue

        for i in range(1, l - 1):
            prev_val = objective_values[sorted_front[i - 1], m]
            next_val = objective_values[sorted_front[i + 1], m]
            distances[sorted_front[i]] += (next_val - prev_val) / obj_range

    return distances

def nsga2_select_clients(
    objective_values: np.ndarray,
    target_count: int,
    use_constraints: bool = True
) -> Tuple[List[int], List[List[int]], Dict[int, float]]:
    """
    Selects the top target_count clients using NSGA-II non-dominated sorting and crowding distance.
    """
    cv = compute_constraint_violations(objective_values) if use_constraints else None
    fronts = fast_non_dominated_sort(objective_values, constraint_violations=cv)

    selected_clients = []
    all_distances = {}

    for front in fronts:
        distances = compute_crowding_distance(objective_values, front)
        all_distances.update(distances)

        if len(selected_clients) + len(front) <= target_count:
            selected_clients.extend(front)
        else:
            remaining = target_count - len(selected_clients)
            sorted_by_dist = sorted(front, key=lambda idx: distances[idx], reverse=True)
            selected_clients.extend(sorted_by_dist[:remaining])
            break

    return selected_clients, fronts, all_distances

def aggregate_nsga2(
    updates: List[torch.Tensor],
    objective_values: np.ndarray,
    target_count: int = None,
    use_constraints: bool = True
) -> Tuple[torch.Tensor, List[int], List[List[int]]]:
    """
    Aggregates updates by retaining only the Pareto-optimal clients selected by NSGA-II.
    """
    K = len(updates)
    if target_count is None:
        target_count = max(2, int(K * 0.7))

    selected_clients, fronts, _ = nsga2_select_clients(
        objective_values,
        target_count=target_count,
        use_constraints=use_constraints
    )

    selected_tensors = [updates[idx] for idx in selected_clients]
    aggregated_update = torch.stack(selected_tensors, dim=0).mean(dim=0)

    return aggregated_update, selected_clients, fronts
