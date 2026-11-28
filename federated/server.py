"""
Federated Server that orchestrates communication rounds, gathers updates,
evaluates O1, O2, O3 objectives, runs NSGA-II defense or baseline aggregators,
and tracks global model convergence on unseen test subjects.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from typing import List, Dict, Any, Tuple
import copy

from models.har_net import HARClassifier
from data.dataset_loader import HARFederatedData
from .client import FLClient
from .baselines import aggregate_fedavg, aggregate_trimmed_mean, aggregate_krum
from objectives import evaluate_all_objectives
from algorithms.nsga2_engine import aggregate_nsga2

class FLServer:
    def __init__(
        self,
        config,
        federated_data: HARFederatedData,
        defense_method: str = "nsga2",
        attack_type: str = "label_flipping",
        byzantine_ratio: float = 0.3,
        device: torch.device = None
    ):
        self.config = config
        self.data = federated_data
        self.defense_method = defense_method
        self.attack_type = attack_type
        self.byzantine_ratio = byzantine_ratio
        self.device = device if device is not None else torch.device("cpu")

        # Initialize global model
        self.global_model = HARClassifier(
            input_dim=config.input_dim,
            hidden_dim1=config.hidden_dim1,
            hidden_dim2=config.hidden_dim2,
            num_classes=config.num_classes,
            dropout=config.dropout
        ).to(self.device)

        self.val_loader = self.data.get_val_loader(batch_size=64)
        self.test_loader = self.data.get_test_loader(batch_size=64)
        self.criterion = nn.CrossEntropyLoss()

        # Initialize clients
        self.clients = self._init_clients()
        self.history = {
            'round': [],
            'test_acc': [],
            'test_loss': [],
            'byzantine_detected': [],
            'benign_kept': []
        }

    def _init_clients(self) -> List[FLClient]:
        clients = []
        total_clients = len(self.data.client_data)
        num_byzantine = int(total_clients * self.byzantine_ratio)
        
        # Byzantine client assignments using deterministic seed
        rng = np.random.RandomState(self.config.seed)
        byzantine_set = set(rng.choice(total_clients, size=num_byzantine, replace=False))
        
        for c_id in range(total_clients):
            is_byz = (c_id in byzantine_set)
            loader = self.data.get_client_loader(c_id, batch_size=self.config.local_batch_size)
            client = FLClient(
                client_id=c_id,
                data_loader=loader,
                is_byzantine=is_byz,
                attack_type=self.attack_type,
                scaling_factor=self.config.scaling_factor,
                noise_std=self.config.noise_std,
                device=self.device
            )
            clients.append(client)
            
        print(f"Initialized {total_clients} clients: {total_clients - num_byzantine} benign, {num_byzantine} Byzantine (Attack: {self.attack_type})")
        return clients

    def run_round(self, round_num: int) -> Dict[str, Any]:
        """Runs one full communication round."""
        # 1. Stratified sampling to ensure exact byzantine_ratio per round
        total_clients = len(self.clients)
        if self.config.clients_per_round >= total_clients:
            sampled_clients = self.clients
        else:
            num_byz_in_round = max(1, int(self.config.clients_per_round * self.byzantine_ratio))
            num_benign_in_round = self.config.clients_per_round - num_byz_in_round

            benign_pool = [c for c in self.clients if not c.is_byzantine]
            byz_pool = [c for c in self.clients if c.is_byzantine]

            round_rng = np.random.RandomState(self.config.seed + round_num)
            selected_benign = [benign_pool[i] for i in round_rng.choice(len(benign_pool), size=num_benign_in_round, replace=False)]
            selected_byz = [byz_pool[i] for i in round_rng.choice(len(byz_pool), size=num_byz_in_round, replace=False)]

            sampled_clients = selected_benign + selected_byz
            round_rng.shuffle(sampled_clients)
        
        # 2. Local on-device training
        flat_updates = []
        layer_updates = []
        byzantine_status = []
        
        for client in sampled_clients:
            flat_u, layer_u, _ = client.local_train(
                self.global_model,
                local_epochs=self.config.local_epochs,
                local_lr=self.config.local_lr
            )
            flat_updates.append(flat_u)
            layer_updates.append(layer_u)
            byzantine_status.append(client.is_byzantine)

        byz_indices = [i for i, is_b in enumerate(byzantine_status) if is_b]
        benign_indices = [i for i, is_b in enumerate(byzantine_status) if not is_b]

        # 3. Aggregate according to chosen defense
        selected_indices = list(range(len(sampled_clients)))
        obj_matrix = None
        fronts = None

        if self.defense_method == "fedavg":
            # No defense
            global_update = aggregate_fedavg(flat_updates)
            
        elif self.defense_method == "trimmed_mean":
            global_update = aggregate_trimmed_mean(flat_updates, trim_ratio=self.config.baseline_trim_ratio)
            
        elif self.defense_method == "krum":
            num_byz_est = len(byz_indices)
            global_update, selected_indices = aggregate_krum(
                flat_updates,
                num_byzantine=num_byz_est,
                m_selected=max(1, len(sampled_clients) - num_byz_est)
            )

        elif self.defense_method == "nsga2":
            # Multi-objective Pareto defense (O1 + O2 + O3)
            obj_matrix, obj_dict = evaluate_all_objectives(
                self.global_model,
                flat_updates,
                layer_updates,
                self.val_loader,
                trim_ratio=self.config.o1_trim_ratio,
                top_r=self.config.o2_top_r,
                server_lr=self.config.server_lr
            )
            
            target_count = len(benign_indices)
            global_update, selected_indices, fronts = aggregate_nsga2(
                flat_updates,
                obj_matrix,
                target_count=target_count
            )

        # 4. Update global model: θ = θ - server_lr * global_update
        current_params = self.global_model.get_flat_params()
        new_params = current_params - self.config.server_lr * global_update
        self.global_model.set_flat_params(new_params)

        # 5. Evaluate on unseen test dataset
        test_acc, test_loss = self.evaluate()

        # Byzantine detection metrics
        true_positives = sum(1 for idx in byz_indices if idx not in selected_indices)
        byz_detection_rate = (true_positives / len(byz_indices)) if len(byz_indices) > 0 else 1.0
        benign_kept_rate = (sum(1 for idx in benign_indices if idx in selected_indices) / len(benign_indices)) if len(benign_indices) > 0 else 1.0

        round_info = {
            'round': round_num,
            'test_acc': test_acc,
            'test_loss': test_loss,
            'byzantine_detected': byz_detection_rate,
            'benign_kept': benign_kept_rate,
            'obj_matrix': obj_matrix,
            'fronts': fronts,
            'selected_clients': selected_indices,
            'byz_indices': byz_indices
        }

        self.history['round'].append(round_num)
        self.history['test_acc'].append(test_acc)
        self.history['test_loss'].append(test_loss)
        self.history['byzantine_detected'].append(byz_detection_rate)
        self.history['benign_kept'].append(benign_kept_rate)

        return round_info

    def evaluate(self) -> Tuple[float, float]:
        """Evaluates global model on test set."""
        self.global_model.eval()
        total_correct = 0
        total_samples = 0
        total_loss = 0.0

        with torch.no_grad():
            for X, y in self.test_loader:
                X, y = X.to(self.device), y.to(self.device)
                logits = self.global_model(X)
                loss = self.criterion(logits, y)
                preds = torch.argmax(logits, dim=1)
                
                total_correct += (preds == y).sum().item()
                total_loss += loss.item() * len(y)
                total_samples += len(y)

        acc = total_correct / max(1, total_samples)
        avg_loss = total_loss / max(1, total_samples)
        return acc, avg_loss
