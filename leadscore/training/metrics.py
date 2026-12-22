"""Evaluation metrics, including the business metric.

Business metric: "capture@k". If the sales team only calls the top k% of leads by score, what
share of all the conversions do they reach? It answers the question a sales manager asks,
unlike AUC.

Note the ceiling: with a 38% conversion rate, the top 20% of leads can contain at most
20 / 38 = 53% of all conversions. Reports show this ceiling so capture numbers aren't misread.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def capture_at(y_true, scores, share: float) -> float:
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    positives = y.sum()
    if positives == 0:
        return float("nan")
    k = max(1, math.ceil(share * len(y)))
    order = np.argsort(-s, kind="stable")
    return float(y[order[:k]].sum() / positives)


def evaluate(y_true, probabilities) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    base_rate = float(y.mean())
    both_classes = len(np.unique(y)) == 2
    capture_20 = capture_at(y, p, 0.20)
    return {
        "n": int(len(y)),
        "base_rate": base_rate,
        "roc_auc": float(roc_auc_score(y, p)) if both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if both_classes else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "capture_at_10": capture_at(y, p, 0.10),
        "capture_at_20": capture_20,
        "capture_at_30": capture_at(y, p, 0.30),
        "capture_ceiling_at_20": min(1.0, 0.20 / base_rate) if base_rate > 0 else float("nan"),
        "lift_at_20": capture_20 / 0.20,
    }


def gains_curve(y_true, scores, points: int = 20) -> list[dict[str, float]]:
    return [
        {"share": round(s, 3), "capture": capture_at(y_true, scores, s)}
        for s in np.linspace(1 / points, 1.0, points)
    ]


def calibration_table(y_true, probabilities, bins: int = 10) -> list[dict[str, float]]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "mean_predicted": float(p[mask].mean()),
                "observed_rate": float(y[mask].mean()),
                "count": int(mask.sum()),
            }
        )
    return rows
