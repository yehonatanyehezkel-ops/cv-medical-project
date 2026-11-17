"""Evaluation shared by PCA and the autoencoder.  Owner: student A.

Every method produces one anomaly score per image (higher = more abnormal).
These functions turn scores + true labels into the numbers for the report.

Rule: choose the threshold on the VALIDATION split, then apply that same
threshold to the TEST split.  Never tune anything on test.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def choose_threshold(val_scores: np.ndarray, val_labels: np.ndarray) -> float:
    """Pick the threshold that maximises sensitivity + specificity - 1 (Youden's J)."""
    fpr, tpr, thresholds = roc_curve(val_labels, val_scores)
    # roc_curve's first threshold is +inf ("flag nothing"); skip it so we
    # always return a usable threshold, even when the scores separate poorly.
    finite = np.isfinite(thresholds)
    fpr, tpr, thresholds = fpr[finite], tpr[finite], thresholds[finite]
    return float(thresholds[np.argmax(tpr - fpr)])


def evaluate(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    """ROC-AUC, PR-AUC, and sensitivity/specificity at a fixed threshold."""
    pred = (scores >= threshold).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "threshold": float(threshold),
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def print_report(name: str, result: dict) -> None:
    print(f"[{name}] ROC-AUC {result['roc_auc']:.3f} | PR-AUC {result['pr_auc']:.3f} | "
          f"sensitivity {result['sensitivity']:.3f} | specificity {result['specificity']:.3f} "
          f"| threshold {result['threshold']:.5f}")
