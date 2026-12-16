"""LoRA fine-tuning for financial sentiment classification (transformers + peft)."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from typing import Any

import torch

from fin_lora import LABELS
from fin_lora.config import ExperimentConfig, load_config
from fin_lora.data import Example, class_counts, prepare_dataset
from fin_lora.metrics import compute_metrics
from fin_lora.models import (
    build_prompt,
    load_tokenizer_and_model,
    resolve_label_token_ids,
    score_label_logits,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_training_example(
    tokenizer: Any, text: str, label: str, max_length: int
) -> tuple[list[int], list[int]]:
    """Prompt tokens are masked (-100); only the label token and EOS contribute to loss."""

    prompt_ids = tokenizer(build_prompt(text), add_special_tokens=True)["input_ids"]
    answer_ids = tokenizer(" " + label, add_special_tokens=False)["input_ids"]
    if len(answer_ids) != 1:
        raise ValueError(f"Label {label!r} must be a single token, got {answer_ids}")
    eos_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    input_ids = list(prompt_ids) + list(answer_ids) + eos_ids
    labels = [-100] * len(prompt_ids) + list(answer_ids) + eos_ids
    if len(input_ids) > max_length:
        cut = len(input_ids) - max_length
        input_ids = input_ids[cut:]
        labels = labels[cut:]
    return input_ids, labels


def collate(items: list[tuple[list[int], list[int]]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(ids) for ids, _ in items)
    input_ids: list[list[int]] = []
    label_rows: list[list[int]] = []
    attention_masks: list[list[int]] = []
    for ids, labels in items:
        pad = max_len - len(ids)
        input_ids.append(ids + [pad_token_id] * pad)
        label_rows.append(labels + [-100] * pad)
        attention_masks.append([1] * len(ids) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
    }


def _lr_scale(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return 1.0
    progress = float(step - warmup_steps) / float(total_steps - warmup_steps)
    return max(0.0, 1.0 - progress)


def _evaluate_validation(
    model: Any,
    tokenizer: Any,
    examples: list[Example],
    max_length: int,
    batch_size: int,
    device: str,
) -> dict[str, Any]:
    label_ids = resolve_label_token_ids(tokenizer, LABELS)
    prompts = [build_prompt(ex.text) for ex in examples]
    probs = score_label_logits(model, tokenizer, prompts, label_ids, batch_size, max_length, device)
    preds = [LABELS[max(range(len(LABELS)), key=lambda i: row[i])] for row in probs]
    golds = [ex.label for ex in examples]
    return compute_metrics(golds, preds)


def train_experiment(cfg: ExperimentConfig) -> dict[str, Any]:
    from peft import LoraConfig, get_peft_model

    set_seed(cfg.seed)
    splits = prepare_dataset(cfg)
    train_examples = splits["train"]
    val_examples = splits["validation"]

    tokenizer, model, device, dtype = load_tokenizer_and_model(cfg.model)
    label_ids = resolve_label_token_ids(tokenizer, LABELS)
    for token_id in label_ids:
        if token_id == tokenizer.unk_token_id:
            raise ValueError("Label token resolved to UNK token")

    lora_cfg = LoraConfig(
        task_type="CAUSAL_LM",
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=list(cfg.lora.target_modules),
        bias="none",
    )
    peft_model = get_peft_model(model, lora_cfg)
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())
    peft_model.train()

    encoded = [
        encode_training_example(tokenizer, ex.text, ex.label, cfg.model.max_length)
        for ex in train_examples
    ]
    optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )
    steps_per_epoch = math.ceil(len(encoded) / (cfg.training.batch_size * cfg.training.grad_accum))
    if cfg.training.max_steps is not None:
        total_steps = min(cfg.training.max_steps, steps_per_epoch * cfg.training.epochs)
    else:
        total_steps = steps_per_epoch * cfg.training.epochs
    warmup_steps = int(round(total_steps * cfg.training.warmup_ratio))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _lr_scale(step, total_steps, warmup_steps)
    )

    rng = random.Random(cfg.seed)
    order = list(range(len(encoded)))
    step = 0
    micro_batch = 0
    optimizer.zero_grad()
    loss_sum = 0.0
    loss_count = 0
    epoch_losses: list[float] = []
    start_time = time.perf_counter()

    while step < total_steps:
        rng.shuffle(order)
        epoch_loss_sum = 0.0
        epoch_steps = 0
        for offset in range(0, len(order), cfg.training.batch_size):
            if step >= total_steps:
                break
            batch_indices = order[offset : offset + cfg.training.batch_size]
            batch_items = [encoded[i] for i in batch_indices]
            batch = collate(batch_items, tokenizer.pad_token_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = peft_model(**batch, use_cache=False)
            loss = outputs.loss
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss encountered")
            (loss / cfg.training.grad_accum).backward()
            loss_sum += float(loss.item())
            epoch_loss_sum += float(loss.item())
            loss_count += 1
            micro_batch += 1
            if micro_batch % cfg.training.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in peft_model.parameters() if p.requires_grad],
                    cfg.training.max_grad_norm,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                if cfg.training.logging_steps > 0 and step % cfg.training.logging_steps == 0:
                    print(
                        f"step {step}/{total_steps} loss={loss_sum / max(loss_count, 1):.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e}",
                        flush=True,
                    )
                epoch_steps += 1
        epoch_losses.append(epoch_loss_sum / max(epoch_steps, 1))

    # Flush any leftover accumulated gradient.
    if micro_batch % cfg.training.grad_accum != 0:
        optimizer.step()
        optimizer.zero_grad()

    train_seconds = time.perf_counter() - start_time
    peft_model.eval()
    val_metrics = _evaluate_validation(
        peft_model,
        tokenizer,
        val_examples,
        cfg.model.max_length,
        cfg.inference.batch_size,
        device,
    )

    adapter_dir = cfg.adapter_dir
    adapter_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    final_loss = loss_sum / max(loss_count, 1)
    run_id: str | None = None
    metadata: dict[str, Any] = {
        "experiment": cfg.experiment,
        "seed": cfg.seed,
        "model_name": cfg.model.name,
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "lora": {
            "r": cfg.lora.r,
            "alpha": cfg.lora.alpha,
            "dropout": cfg.lora.dropout,
            "target_modules": list(cfg.lora.target_modules),
        },
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_fraction": trainable_params / total_params,
        "train_seconds": train_seconds,
        "epochs_run": cfg.training.epochs,
        "steps": step,
        "final_train_loss": final_loss,
        "epoch_losses": epoch_losses,
        "val_accuracy": val_metrics["accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
        "dataset_sizes": {name: len(items) for name, items in splits.items()},
        "class_counts": {name: class_counts(items) for name, items in splits.items()},
    }
    adapter_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = adapter_dir / "training_metadata.json"

    if cfg.tracking.enabled:
        import os

        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow

        mlflow.set_tracking_uri(cfg.tracking.tracking_uri)
        mlflow.set_experiment(cfg.tracking.experiment_name)
        with mlflow.start_run(run_name=f"{cfg.experiment}-seed{cfg.seed}") as run:
            run_id = run.info.run_id
            mlflow.log_params({f"cfg.{k}": v for k, v in cfg.flat_dict().items()})
            mlflow.log_params(
                {
                    "trainable_params": trainable_params,
                    "total_params": total_params,
                    "device": device,
                    "dtype": metadata["dtype"],
                    "dataset.train_size": len(train_examples),
                    "dataset.val_size": len(val_examples),
                    "dataset.test_size": len(splits["test"]),
                }
            )
            mlflow.log_metrics(
                {
                    "final_train_loss": final_loss,
                    "val_accuracy": val_metrics["accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                    "train_seconds": train_seconds,
                }
            )
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            mlflow.log_artifact(str(metadata_path))
            mlflow.log_artifacts(str(adapter_dir), artifact_path="adapter")
    else:
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    metadata["mlflow_run_id"] = run_id
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"done: val_acc={val_metrics['accuracy']:.3f} val_macro_f1={val_metrics['macro_f1']:.3f} "
        f"trainable_params={trainable_params} train_seconds={train_seconds:.2f}",
        flush=True,
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA fine-tune the configured model")
    parser.add_argument("--config", required=True, help="Path to experiment YAML")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train_experiment(cfg)


if __name__ == "__main__":
    main()
