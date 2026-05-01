"""Evaluation metrics for predictive maintenance models.

We expose:

- ``regression_metrics`` for RUL prediction (MAE, RMSE, R^2, NASA score).
- ``classification_metrics`` for failure-within-N-cycles (acc/precision/recall/F1/AUC).
- ``threshold_alert_metrics`` to study the trade-off between detection
  accuracy and lead time for maintenance alerts.

The NASA scoring function (Saxena et al., 2008) penalises late predictions
more heavily than early ones — a property aligned with the cost asymmetry
between false alarms and missed failures.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# Regression metrics
# ---------------------------------------------------------------------------


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Asymmetric scoring used in the PHM 2008 challenge.

    Late predictions (y_pred > y_true): exponentially penalised with a/10 = 1/10.
    Early predictions (y_pred < y_true): exponentially penalised with a/13 = 1/13.
    """
    d = y_pred - y_true
    score = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(score))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    var = float(np.var(y_true))
    r2 = float(1.0 - np.mean(err ** 2) / var) if var > 0 else float("nan")
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "nasa_score": nasa_score(y_true, y_pred),
        "n": int(len(y_true)),
    }


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, float]:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "support_pos": int(np.sum(y_true == 1)),
        "support_neg": int(np.sum(y_true == 0)),
    }
    if y_prob is not None and len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        out["pr_auc"] = float(average_precision_score(y_true, y_prob))
    return out


# ---------------------------------------------------------------------------
# Trade-off analysis: alerts derived from RUL predictions
# ---------------------------------------------------------------------------


@dataclass
class AlertTradeoff:
    threshold: float
    precision: float
    recall: float
    f1: float
    mean_lead_time: float        # average cycles before failure that an alert was raised
    false_alarm_rate: float


def alert_tradeoff(
    rul_pred: np.ndarray,
    rul_true: np.ndarray,
    horizon: int,
    thresholds: np.ndarray | None = None,
) -> list[AlertTradeoff]:
    """For each RUL alert threshold, compute precision/recall/lead-time.

    A *positive* engine is one whose true RUL is at or below ``horizon``
    (i.e. it really is close to failure). An *alert* is raised when
    ``rul_pred <= threshold``. Lead time is the difference between the
    threshold and the true RUL when the alert was correct.
    """
    if thresholds is None:
        thresholds = np.linspace(5, max(60, horizon * 2), 25)

    rul_pred = np.asarray(rul_pred, dtype=float)
    rul_true = np.asarray(rul_true, dtype=float)
    truth_pos = rul_true <= horizon

    tradeoffs: list[AlertTradeoff] = []
    total_neg = int(np.sum(~truth_pos))
    for thr in thresholds:
        alert = rul_pred <= thr
        tp = int(np.sum(alert & truth_pos))
        fp = int(np.sum(alert & ~truth_pos))
        fn = int(np.sum(~alert & truth_pos))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        if tp:
            mean_lead = float(np.mean(rul_true[alert & truth_pos]))
        else:
            mean_lead = float("nan")
        far = fp / total_neg if total_neg else 0.0
        tradeoffs.append(
            AlertTradeoff(
                threshold=float(thr),
                precision=float(precision),
                recall=float(recall),
                f1=float(f1),
                mean_lead_time=float(mean_lead),
                false_alarm_rate=float(far),
            )
        )
    return tradeoffs
