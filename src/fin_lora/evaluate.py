"""Evaluation harness: runs a predictor over examples, computes metrics and latency."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from fin_lora import LABELS
from fin_lora.config import load_config
from fin_lora.data import Example, prepare_dataset
from fin_lora.metrics import compute_metrics, latency_summary
from fin_lora.models import Prediction, select_few_shot


def run_evaluation(
    predictor: Any,
    examples: list[Example],
    batch_size: int,
) -> dict[str, Any]:
    """Evaluate a predictor with batch timing; returns metrics, latency and per-example output."""

    if not examples:
        raise ValueError("No evaluation examples")

    golds: list[str] = []
    preds: list[str] = []
    rows: list[dict[str, Any]] = []
    per_chunk_ms: list[float] = []

    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        texts = [ex.text for ex in chunk]
        t0 = time.perf_counter()
        predictions: list[Prediction] = predictor.predict(texts)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if len(predictions) != len(chunk):
            raise RuntimeError("Predictor returned wrong number of predictions")
        # Per-sample estimate: each chunk contributes elapsed/len(chunk) ms per sample.
        chunk_ms_per_sample = elapsed_ms / len(chunk)
        per_chunk_ms.extend([chunk_ms_per_sample] * len(chunk))
        for ex, pred in zip(chunk, predictions, strict=True):
            golds.append(ex.label)
            preds.append(pred.label)
            rows.append(
                {
                    "text": ex.text,
                    "gold": ex.label,
                    "pred": pred.label,
                    "correct": ex.label == pred.label,
                    "probs": pred.probs,
                }
            )

    metrics = compute_metrics(golds, preds, labels=LABELS)
    latency = latency_summary(per_chunk_ms)
    latency["measurement"] = (
        "mean ms/sample estimated as batch wall-clock (tokenisation + forward + argmax) "
        "divided by batch size; excludes model loading; no warmup pass"
    )
    errors = [row for row in rows if not row["correct"]]
    return {
        "predictor": getattr(predictor, "name", "unknown"),
        "metrics": metrics,
        "latency": latency,
        "predictions": rows,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a predictor on the configured test split"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory")
    parser.add_argument("--out", required=True, help="Output JSON path")
    args = parser.parse_args()

    from fin_lora.models import build_predictor

    cfg = load_config(args.config)
    splits = prepare_dataset(cfg)
    if args.adapter:
        predictor = build_predictor(
            cfg.model, cfg.inference, adapter_path=args.adapter, name="lora_finetuned"
        )
    else:
        few_shot = select_few_shot(splits["train"], cfg.prompt.n_shots)
        predictor = build_predictor(
            cfg.model, cfg.inference, few_shot=few_shot, name="prompting_baseline"
        )
    result = run_evaluation(predictor, splits["test"], cfg.inference.batch_size)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    m = result["metrics"]
    print(
        f"{result['predictor']}: n={m['n']} accuracy={m['accuracy']:.3f} "
        f"macro_f1={m['macro_f1']:.3f} mean_ms={result['latency']['mean_ms_per_sample']:.2f}"
    )
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
