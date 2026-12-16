"""Metric, latency and cost helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from fin_lora import LABELS


def compute_metrics(
    y_true: list[str],
    y_pred: list[str],
    labels: tuple[str, ...] = LABELS,
) -> dict[str, Any]:
    """Accuracy, macro-F1, per-class precision/recall/F1/support and confusion matrix."""

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        raise ValueError("Cannot compute metrics on an empty list")
    valid = set(labels)
    unknown = (set(y_true) | set(y_pred)) - valid
    if unknown:
        raise ValueError(f"Unknown labels: {sorted(unknown)}")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), average=None, zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), average="weighted", zero_division=0
    )
    accuracy = float(np.mean([a == b for a, b in zip(y_true, y_pred, strict=True)]))
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    per_class = {
        label: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(labels)
    }
    return {
        "n": len(y_true),
        "accuracy": accuracy,
        "macro_f1": float(macro[2]),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "weighted_f1": float(weighted[2]),
        "per_class": per_class,
        "labels": list(labels),
        "confusion_matrix": cm.tolist(),
    }


def latency_summary(per_sample_ms: list[float]) -> dict[str, float]:
    """Summarise per-sample latency measurements in milliseconds."""

    if not per_sample_ms:
        raise ValueError("No latency samples provided")
    arr = np.asarray(per_sample_ms, dtype=float)
    return {
        "mean_ms_per_sample": float(arr.mean()),
        "p50_ms_per_sample": float(np.percentile(arr, 50)),
        "p95_ms_per_sample": float(np.percentile(arr, 95)),
        "total_s": float(arr.sum() / 1000.0),
        "n": int(arr.size),
    }


def cost_per_1k(mean_ms_per_sample: float, hourly_usd: float) -> float:
    """Estimated accelerator cost for 1000 predictions at the given hourly rate."""

    if mean_ms_per_sample < 0 or hourly_usd < 0:
        raise ValueError("Latency and hourly rate must be non-negative")
    seconds_per_1k = (mean_ms_per_sample / 1000.0) * 1000.0
    return seconds_per_1k / 3600.0 * hourly_usd


def format_metrics_table(metrics: dict[str, Any]) -> str:
    rows = [
        f"| {label} | {c['precision']:.3f} | {c['recall']:.3f} | {c['f1']:.3f} | {c['support']} |"
        for label, c in metrics["per_class"].items()
    ]
    header = ["| class | precision | recall | f1 | support |", "|---|---|---|---|---|"]
    return "\n".join(header + rows)
