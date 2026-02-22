from typing import Sequence, Dict

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc


def plot_confusion_matrix(cm: np.ndarray, class_names: Sequence[str], save_path: str) -> None:
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_roc_curves(y_true, y_prob, class_names: Sequence[str], save_path: str) -> None:
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    n_classes = y_prob.shape[1]
    plt.figure(figsize=(8, 6))
    for c in range(n_classes):
        y_true_bin = (y_true == c).astype(int)
        fpr, tpr, _ = roc_curve(y_true_bin, y_prob[:, c])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{class_names[c]} (AUC={roc_auc:.2f})")

    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
