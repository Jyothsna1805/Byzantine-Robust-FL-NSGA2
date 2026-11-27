"""
Evaluation metrics module:
Accuracy, Macro Precision, Macro Recall, Macro F1-score, and Confusion Matrix.
"""
import torch
import numpy as np
from typing import Dict, Tuple, Any

ACTIVITY_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING"
]

def compute_detailed_metrics(
    model: torch.nn.Module,
    data_loader,
    device: torch.device = None
) -> Dict[str, Any]:
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for X, y in data_loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    preds = np.array(all_preds)
    targets = np.array(all_targets)
    num_classes = len(ACTIVITY_NAMES)

    # Confusion matrix
    conf_matrix = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(targets, preds):
        conf_matrix[t, p] += 1

    accuracy = np.trace(conf_matrix) / len(targets)

    # Per-class metrics
    precision_per_class = []
    recall_per_class = []
    f1_per_class = []

    for c in range(num_classes):
        tp = conf_matrix[c, c]
        fp = np.sum(conf_matrix[:, c]) - tp
        fn = np.sum(conf_matrix[c, :]) - tp

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        precision_per_class.append(prec)
        recall_per_class.append(rec)
        f1_per_class.append(f1)

    macro_precision = float(np.mean(precision_per_class))
    macro_recall = float(np.mean(recall_per_class))
    macro_f1 = float(np.mean(f1_per_class))

    return {
        'accuracy': float(accuracy),
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'confusion_matrix': conf_matrix,
        'f1_per_class': f1_per_class
    }
