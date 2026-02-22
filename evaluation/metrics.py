from typing import Dict, Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


def compute_classification_metrics(y_true, y_pred, y_prob=None, average: str = "weighted") -> Dict[str, Any]:
    """Compute core classification metrics and return as a dict."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=average, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    results: Dict[str, Any] = {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_weighted": float(f1),
        "confusion_matrix": cm,
        "classification_report": report,
    }

    # ROC-AUC per class if probabilities are provided
    if y_prob is not None:
        y_prob = np.asarray(y_prob)
        try:
            n_classes = y_prob.shape[1]
            roc_auc_per_class = {}
            for c in range(n_classes):
                y_true_bin = (y_true == c).astype(int)
                roc_auc_per_class[c] = roc_auc_score(y_true_bin, y_prob[:, c])
            results["roc_auc_per_class"] = roc_auc_per_class
        except Exception:
            results["roc_auc_per_class"] = None

    return results
