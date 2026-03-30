"""
Evaluation metrics for binary classification.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    log_loss,
    roc_auc_score,
)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """
    Compute standard binary classification metrics.

    Args:
        y_true: Ground-truth labels (0/1).
        y_prob: Predicted probabilities for the positive class.

    Returns:
        Dict with keys: auc_roc, auc_pr, log_loss.
    """
    return {
        "auc_roc":  float(roc_auc_score(y_true, y_prob)),
        "auc_pr":   float(average_precision_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
    }
