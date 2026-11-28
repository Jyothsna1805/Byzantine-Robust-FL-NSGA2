"""
Run this inside your BTP_Implement folder (where PyTorch is installed):
    python export_loss_history.py
It re-runs the sign-inversion benchmark (same settings/seed as run_simulation.py) and saves the
per-round test loss and accuracy of all four methods to results/history_sign_inversion.json.
Copy that JSON next to make_poster.py as  loss_history.json  and re-run make_poster.py.
"""
import json, os, time, torch, numpy as np
from evaluation.metrics import compute_detailed_metrics
from config import FLConfig
from data.dataset_loader import HARFederatedData
from federated.server import FLServer

ATTACK, ROUNDS, BYZ, CPR = "sign_inversion", 15, 0.3, 10
os.makedirs("results", exist_ok=True)
cfg = FLConfig(num_rounds=ROUNDS, attack_type=ATTACK, byzantine_ratio=BYZ,
               clients_per_round=CPR, output_dir="results")
fed = HARFederatedData(dataset_dir=cfg.dataset_dir, cache_path=cfg.cache_path,
                       total_train_clients=cfg.total_train_clients,
                       val_subjects_count=cfg.val_subjects_count, seed=cfg.seed)
out = {}
for m in ["fedavg", "trimmed_mean", "krum", "nsga2"]:
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    t0 = time.time()
    s = FLServer(config=cfg, federated_data=fed, defense_method=m, attack_type=ATTACK, byzantine_ratio=BYZ)
    for r in range(1, ROUNDS + 1):
        s.run_round(r)
    det = compute_detailed_metrics(s.global_model, s.test_loader)
    out[m] = {"test_loss": [float(x) for x in s.history["test_loss"]],
              "test_acc": [float(x) for x in s.history["test_acc"]],
              "summary": {"acc": det["accuracy"] * 100, "f1": det["macro_f1"] * 100,
                          "det": float(np.mean(s.history["byzantine_detected"])) * 100,
                          "loss": float(s.history["test_loss"][-1]), "time": time.time() - t0}}
    print(m, "final loss", round(out[m]["test_loss"][-1], 4), "final acc", round(out[m]["test_acc"][-1] * 100, 2))
json.dump(out, open("results/history_sign_inversion.json", "w"), indent=2)
print("saved results/history_sign_inversion.json")
