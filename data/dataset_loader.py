"""
UCI HAR Dataset loader and non-IID client partitioner.
Partitions the 30 subjects into distinct client edge devices, server validation set, and global test set.
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple

class HARDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        # Convert 1-indexed labels (1..6) to 0-indexed (0..5)
        self.y = torch.tensor(y - 1, dtype=torch.long) if y.min() == 1 else torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class HARFederatedData:
    def __init__(self, dataset_dir: str, cache_path: str, total_train_clients: int = 20, val_subjects_count: int = 2, seed: int = 42):
        self.dataset_dir = dataset_dir
        self.cache_path = cache_path
        self.total_train_clients = total_train_clients
        self.val_subjects_count = val_subjects_count
        self.seed = seed
        
        self.client_data: Dict[int, HARDataset] = {}
        self.server_val_dataset: HARDataset = None
        self.global_test_dataset: HARDataset = None
        
        self._load_and_partition()

    def _load_raw(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if os.path.exists(self.cache_path):
            data = np.load(self.cache_path)
            return (data['X_train'], data['y_train'], data['sub_train'],
                    data['X_test'], data['y_test'], data['sub_test'])
        
        # Load from raw txt files
        print("Loading UCI HAR txt files (first time)...")
        train_dir = os.path.join(self.dataset_dir, "train")
        test_dir = os.path.join(self.dataset_dir, "test")
        
        X_train = np.loadtxt(os.path.join(train_dir, "X_train.txt"))
        y_train = np.loadtxt(os.path.join(train_dir, "y_train.txt"))
        sub_train = np.loadtxt(os.path.join(train_dir, "subject_train.txt"))
        
        X_test = np.loadtxt(os.path.join(test_dir, "X_test.txt"))
        y_test = np.loadtxt(os.path.join(test_dir, "y_test.txt"))
        sub_test = np.loadtxt(os.path.join(test_dir, "subject_test.txt"))
        
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        np.savez_compressed(self.cache_path,
                            X_train=X_train, y_train=y_train, sub_train=sub_train,
                            X_test=X_test, y_test=y_test, sub_test=sub_test)
        return X_train, y_train, sub_train, X_test, y_test, sub_test

    def _load_and_partition(self):
        X_train, y_train, sub_train, X_test, y_test, sub_test = self._load_raw()

        # Combine all data to have clean subject-based control
        X_all = np.vstack([X_train, X_test])
        y_all = np.concatenate([y_train, y_test])
        sub_all = np.concatenate([sub_train, sub_test]).astype(int)

        unique_subjects = np.unique(sub_all)
        rng = np.random.RandomState(self.seed)
        shuffled_subjects = rng.permutation(unique_subjects)

        # Subject allocation:
        # e.g., 20 training clients, 2 server validation subjects, remaining 8 test subjects
        train_subs = shuffled_subjects[:self.total_train_clients]
        val_subs = shuffled_subjects[self.total_train_clients:self.total_train_clients + self.val_subjects_count]
        test_subs = shuffled_subjects[self.total_train_clients + self.val_subjects_count:]

        # 1. Create client datasets
        for client_id, sub_id in enumerate(train_subs):
            mask = (sub_all == sub_id)
            self.client_data[client_id] = HARDataset(X_all[mask], y_all[mask])

        # 2. Server validation dataset (held out, clean)
        val_mask = np.isin(sub_all, val_subs)
        self.server_val_dataset = HARDataset(X_all[val_mask], y_all[val_mask])

        # 3. Global test dataset (unseen subjects)
        test_mask = np.isin(sub_all, test_subs)
        self.global_test_dataset = HARDataset(X_all[test_mask], y_all[test_mask])

        print(f"Data partitioning complete:")
        print(f" - {len(self.client_data)} local clients (Subjects: {train_subs})")
        print(f" - Server validation set: {len(self.server_val_dataset)} samples (Subjects: {val_subs})")
        print(f" - Global test set: {len(self.global_test_dataset)} samples (Subjects: {test_subs})")

    def get_client_loader(self, client_id: int, batch_size: int = 32, shuffle: bool = True) -> DataLoader:
        return DataLoader(self.client_data[client_id], batch_size=batch_size, shuffle=shuffle)

    def get_val_loader(self, batch_size: int = 64) -> DataLoader:
        return DataLoader(self.server_val_dataset, batch_size=batch_size, shuffle=False)

    def get_test_loader(self, batch_size: int = 64) -> DataLoader:
        return DataLoader(self.global_test_dataset, batch_size=batch_size, shuffle=False)
