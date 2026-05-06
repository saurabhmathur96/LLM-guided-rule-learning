"""
Evaluation metrics for binary classification.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """
    Compute standard binary classification metrics.

    Args:
        y_true: Ground-truth labels (0/1).
        y_prob: Predicted probabilities for the positive class.

    Returns:
        Dict with keys:
          auc_roc, auc_pr, log_loss,
          accuracy, precision, recall, f1, brier.
    """
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "auc_roc":  float(roc_auc_score(y_true, y_prob)),
        "auc_pr":   float(average_precision_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }
