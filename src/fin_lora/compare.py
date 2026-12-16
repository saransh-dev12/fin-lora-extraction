"""Compare prompting baseline vs LoRA fine-tuned model (metrics, latency, cost, errors)."""

from __future__ import annotations

import argparse
import gc
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from fin_lora.config import ExperimentConfig, load_config
from fin_lora.data import prepare_dataset
from fin_lora.evaluate import run_evaluation
from fin_lora.metrics import cost_per_1k, format_metrics_table
from fin_lora.models import build_predictor, select_few_shot


def _adapter_size_mib(adapter_dir: Path) -> dict[str, float | None]:
    if not adapter_dir.exists():
        return {"weights_mib": None, "dir_mib": None}
    files = [p for p in adapter_dir.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    weights = sum(p.stat().st_size for p in files if p.suffix in {".safetensors", ".bin", ".pt"})
    return {
        "weights_mib": weights / (1024 * 1024),
        "dir_mib": total / (1024 * 1024),
    }


def _confusion_pairs(eval_result: dict[str, Any]) -> list[dict[str, Any]]:
    counts = Counter((row["gold"], row["pred"]) for row in eval_result["errors"])
    return [
        {"gold": gold, "pred": pred, "count": count} for (gold, pred), count in counts.most_common()
    ]


def _error_section(model_name: str, eval_result: dict[str, Any], max_examples: int = 8) -> str:
    errors = eval_result["errors"]
    lines = [
        f"### {model_name}",
        "",
        f"Total misclassified on test split: **{len(errors)} / {eval_result['metrics']['n']}**",
        "",
    ]
    if not errors:
        lines.append("No misclassified examples.")
        lines.append("")
        return "\n".join(lines)
    lines.append("| gold | pred | count |")
    lines.append("|---|---|---|")
    for pair in _confusion_pairs(eval_result):
        lines.append(f"| {pair['gold']} | {pair['pred']} | {pair['count']} |")
    lines.append("")
    lines.append(f"First {min(max_examples, len(errors))} misclassified examples:")
    lines.append("")
    for row in errors[:max_examples]:
        confidence = row["probs"][row["pred"]]
        lines.append(
            f"- gold=`{row['gold']}` pred=`{row['pred']}` (p={confidence:.3f}): {row['text']}"
        )
    lines.append("")
    return "\n".join(lines)


def build_report(
    cfg: ExperimentConfig,
    adapter_dir: Path,
    baseline_result: dict[str, Any],
    lora_result: dict[str, Any],
    split_sizes: dict[str, int],
    training_metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    rate = cfg.inference.gpu_hourly_usd
    baseline_latency = baseline_result["latency"]["mean_ms_per_sample"]
    lora_latency = lora_result["latency"]["mean_ms_per_sample"]
    report: dict[str, Any] = {
        "experiment": cfg.experiment,
        "seed": cfg.seed,
        "model_name": cfg.model.name,
        "dataset": {
            "source": cfg.data.source,
            "path": cfg.data.path,
            "hf_name": cfg.data.hf_name if cfg.data.source == "hf" else None,
            "hf_config": cfg.data.hf_config if cfg.data.source == "hf" else None,
        },
        "split_sizes": split_sizes,
        "prompting_baseline": {
            "name": baseline_result["predictor"],
            "few_shot": cfg.prompt.n_shots,
            "metrics": baseline_result["metrics"],
            "latency": baseline_result["latency"],
            "cost_per_1k_usd": cost_per_1k(baseline_latency, rate),
            "confusion_pairs": _confusion_pairs(baseline_result),
        },
        "lora_finetuned": {
            "name": lora_result["predictor"],
            "adapter_dir": str(adapter_dir),
            "adapter_size": _adapter_size_mib(adapter_dir),
            "metrics": lora_result["metrics"],
            "latency": lora_result["latency"],
            "cost_per_1k_usd": cost_per_1k(lora_latency, rate),
            "confusion_pairs": _confusion_pairs(lora_result),
        },
        "delta_lora_minus_baseline": {
            "accuracy": lora_result["metrics"]["accuracy"] - baseline_result["metrics"]["accuracy"],
            "macro_f1": lora_result["metrics"]["macro_f1"] - baseline_result["metrics"]["macro_f1"],
            "mean_ms_per_sample": lora_latency - baseline_latency,
        },
        "cost_assumption": {
            "gpu_hourly_usd": rate,
            "note": (
                "cost_per_1k_usd = measured mean latency in hours per 1000 samples * "
                "gpu_hourly_usd; a hypothetical accelerator rate, not a bill. "
                "0.0 means no cost is claimed (local CPU smoke run)."
            ),
        },
        "training_metadata": training_metadata,
        "training_cost_usd": (
            training_metadata["train_seconds"] / 3600.0 * rate
            if training_metadata and "train_seconds" in training_metadata
            else None
        ),
    }
    return report


def render_markdown(
    report: dict[str, Any],
    baseline_result: dict[str, Any],
    lora_result: dict[str, Any],
    config_path: str,
) -> str:
    baseline_metrics = report["prompting_baseline"]["metrics"]
    lora_metrics = report["lora_finetuned"]["metrics"]
    baseline_latency = report["prompting_baseline"]["latency"]
    lora_latency = report["lora_finetuned"]["latency"]
    delta = report["delta_lora_minus_baseline"]
    rate = report["cost_assumption"]["gpu_hourly_usd"]
    train_meta = report["training_metadata"] or {}

    lines: list[str] = [
        f"# Comparison report: {report['experiment']}",
        "",
        f"- Seed: `{report['seed']}`",
        f"- Base model: `{report['model_name']}`",
        f"- Dataset source: `{report['dataset']['source']}`"
        + (
            f" (`{report['dataset']['hf_name']}` / `{report['dataset']['hf_config']}`)"
            if report["dataset"]["source"] == "hf"
            else f" (`{report['dataset']['path']}`)"
        ),
        f"- Split sizes: train={report['split_sizes']['train']}, "
        f"validation={report['split_sizes']['validation']}, test={report['split_sizes']['test']}",
        f"- Prompting baseline few-shot examples: {report['prompting_baseline']['few_shot']}",
        f"- Reproduce: `python -m fin_lora.train --config {config_path}` then "
        f"`python -m fin_lora.compare --config {config_path}`",
        "",
        "> This report is generated by `fin_lora.compare` strictly from the run above. "
        "If `experiment` starts with `smoke`, treat numbers as pipeline smoke-test evidence only.",
        "",
        "## Test-set metrics",
        "",
        "| model | accuracy | macro-F1 | weighted-F1 | "
        + " | ".join(f"{label} F1" for label in baseline_metrics["labels"])
        + " |",
        "|---|---|---|---|" + "---|" * len(baseline_metrics["labels"]),
    ]
    for label, metrics in (
        ("prompting_baseline", baseline_metrics),
        ("lora_finetuned", lora_metrics),
    ):
        class_f1 = " | ".join(
            f"{metrics['per_class'][cls]['f1']:.3f}" for cls in baseline_metrics["labels"]
        )
        lines.append(
            f"| {label} | {metrics['accuracy']:.3f} | {metrics['macro_f1']:.3f} | "
            f"{metrics['weighted_f1']:.3f} | {class_f1} |"
        )
    lines.extend(
        [
            "",
            f"Delta (LoRA - baseline): accuracy `{delta['accuracy']:+.3f}`, "
            f"macro-F1 `{delta['macro_f1']:+.3f}`.",
            "",
            f"## Efficiency ($n_{{\\text{{test}}}} = {baseline_metrics['n']}$)",
            "",
            "| model | mean ms/sample | p50 ms/sample | p95 ms/sample | "
            "est. cost / 1k predictions (USD) |",
            "|---|---|---|---|---|",
            f"| prompting_baseline | {baseline_latency['mean_ms_per_sample']:.2f} | "
            f"{baseline_latency['p50_ms_per_sample']:.2f} | "
            f"{baseline_latency['p95_ms_per_sample']:.2f} | "
            f"{report['prompting_baseline']['cost_per_1k_usd']:.4f} |",
            f"| lora_finetuned | {lora_latency['mean_ms_per_sample']:.2f} | "
            f"{lora_latency['p50_ms_per_sample']:.2f} | "
            f"{lora_latency['p95_ms_per_sample']:.2f} | "
            f"{report['lora_finetuned']['cost_per_1k_usd']:.4f} |",
            "",
            f"- Latency measurement: {baseline_latency['measurement']}",
            f"- Cost assumption: accelerator rate `${rate:.2f}/hour` (hypothetical; 0 means "
            "not claimed). Cost = latency hours per 1000 samples x hourly rate.",
            (
                "- LoRA adapter weights on disk: "
                f"{report['lora_finetuned']['adapter_size']['weights_mib']:.3f} MiB "
                "(whole adapter dir including tokenizer/metadata: "
                f"{report['lora_finetuned']['adapter_size']['dir_mib']:.3f} MiB)"
                if report["lora_finetuned"]["adapter_size"]["weights_mib"] is not None
                else "- LoRA adapter size on disk: n/a"
            ),
        ]
    )
    if train_meta:
        lines.extend(
            [
                f"- Trainable parameters: {train_meta.get('trainable_params')} / "
                f"{train_meta.get('total_params')} "
                f"({100.0 * train_meta.get('trainable_fraction', 0.0):.3f}%)",
                f"- Training time: {train_meta.get('train_seconds', 0.0):.2f} s on "
                f"`{train_meta.get('device')}` "
                f"(estimated training cost: ${report['training_cost_usd']:.4f})",
                f"- Validation metrics after training: accuracy "
                f"{train_meta.get('val_accuracy', 0.0):.3f}, macro-F1 "
                f"{train_meta.get('val_macro_f1', 0.0):.3f}",
            ]
        )
    lines.extend(
        [
            "",
            "## Per-class metrics",
            "",
            "### prompting_baseline",
            "",
            format_metrics_table(baseline_metrics),
            "",
            "### lora_finetuned",
            "",
            format_metrics_table(lora_metrics),
            "",
            "## Error analysis",
            "",
            _error_section("prompting_baseline", baseline_result),
            _error_section("lora_finetuned", lora_result),
        ]
    )
    return "\n".join(lines)


def run_compare(cfg: ExperimentConfig, adapter_dir: Path, out_dir: Path) -> dict[str, Any]:
    if not adapter_dir.exists():
        raise FileNotFoundError(
            f"Adapter directory {adapter_dir} not found; run `python -m fin_lora.train` first"
        )
    splits = prepare_dataset(cfg)
    test_examples = splits["test"]
    few_shot = select_few_shot(splits["train"], cfg.prompt.n_shots)

    baseline = build_predictor(
        cfg.model, cfg.inference, few_shot=few_shot, name="prompting_baseline"
    )
    baseline_result = run_evaluation(baseline, test_examples, cfg.inference.batch_size)
    del baseline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    lora = build_predictor(
        cfg.model, cfg.inference, adapter_path=adapter_dir, name="lora_finetuned"
    )
    lora_result = run_evaluation(lora, test_examples, cfg.inference.batch_size)

    metadata_path = adapter_dir / "training_metadata.json"
    training_metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else None
    )
    report = build_report(
        cfg,
        adapter_dir,
        baseline_result,
        lora_result,
        {name: len(items) for name, items in splits.items()},
        training_metadata,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, result in (("baseline", baseline_result), ("lora", lora_result)):
        with (out_dir / f"predictions_{name}.jsonl").open("w", encoding="utf-8") as fh:
            for row in result["predictions"]:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"report": report, "baseline_result": baseline_result, "lora_result": lora_result}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare prompting baseline vs LoRA adapter")
    parser.add_argument("--config", required=True, help="Path to experiment YAML")
    parser.add_argument(
        "--adapter", default=None, help="Adapter dir (default: <output_dir>/adapter)"
    )
    parser.add_argument("--out", default=None, help="Report dir (default: <output_dir>/reports)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    adapter_dir = Path(args.adapter) if args.adapter else cfg.adapter_dir
    out_dir = Path(args.out) if args.out else Path(cfg.output_dir) / "reports"
    result = run_compare(cfg, adapter_dir, out_dir)
    markdown = render_markdown(
        result["report"], result["baseline_result"], result["lora_result"], args.config
    )
    report_path = out_dir / "comparison.md"
    report_path.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"\nWrote {report_path} and {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
