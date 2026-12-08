"""Filtered ranking and average precision, with explicit tie handling."""
from __future__ import annotations
import numpy as np


def rank(logits, target_index: int) -> float:
    scores = np.asarray(logits, dtype=np.float64)
    target = scores[target_index]
    # Average (midrank) tie convention.
    return 1.0 + float((scores > target).sum()) + 0.5 * float((scores == target).sum() - 1)


def ranking_metrics(ranks) -> dict:
    x = np.asarray(ranks, dtype=np.float64)
    if not len(x):
        return {"count": 0}
    return {"count": len(x), "MRR": float((1/x).mean()),
            **{f"HITS@{k}": float((x <= k).mean()) for k in (1, 3, 10)}}


def average_precision(labels, scores) -> float:
    y, s = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if len(y) != len(s) or not np.isfinite(s).all() or not (y == 1).any():
        raise ValueError("Average precision requires finite scores and positives")
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    ends = np.r_[np.where(s[:-1] != s[1:])[0], len(s)-1]
    tp = np.cumsum(y)[ends]
    precision = tp / (ends + 1)
    return float(np.sum(np.diff(np.r_[0, tp]) * precision) / tp[-1])
