"""Model interface and prompting baseline (label-logit scoring on a causal LM)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from fin_lora import LABELS
from fin_lora.config import InferenceConfig, ModelConfig
from fin_lora.data import Example

INSTRUCTION = (
    "Classify the sentiment of the following financial news sentence as "
    "negative, neutral, or positive."
)


@dataclass
class Prediction:
    label: str
    probs: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "probs": self.probs}


def build_prompt(text: str, few_shot: list[Example] | tuple[Example, ...] = ()) -> str:
    """Build the prompt whose next token is expected to be a sentiment label."""

    lines = [INSTRUCTION, ""]
    for ex in few_shot:
        lines.append(f"Sentence: {ex.text}")
        lines.append(f"Sentiment: {ex.label}")
        lines.append("")
    lines.append(f"Sentence: {text}")
    lines.append("Sentiment:")
    return "\n".join(lines)


def select_few_shot(
    examples: list[Example], n_shots: int, labels: tuple[str, ...] = LABELS
) -> list[Example]:
    """Deterministically pick a class-balanced set of few-shot examples."""

    if n_shots <= 0:
        return []
    if n_shots > len(examples):
        raise ValueError(
            f"n_shots={n_shots} exceeds number of available examples ({len(examples)})"
        )
    by_label: dict[str, list[Example]] = defaultdict(list)
    for ex in examples:
        by_label[ex.label].append(ex)
    for label in by_label:
        by_label[label].sort(key=lambda ex: ex.text)
    chosen: list[Example] = []
    indices = {label: 0 for label in labels}
    while len(chosen) < n_shots:
        progressed = False
        for label in labels:
            pool = by_label.get(label, [])
            idx = indices[label]
            if idx < len(pool) and len(chosen) < n_shots:
                chosen.append(pool[idx])
                indices[label] = idx + 1
                progressed = True
        if not progressed:
            break
    if len(chosen) < n_shots:
        raise ValueError(f"Could only select {len(chosen)} few-shot examples (requested {n_shots})")
    return chosen


def resolve_label_token_ids(tokenizer: Any, labels: tuple[str, ...] = LABELS) -> list[int]:
    """Map each label to a single token id (with the leading space used in prompts)."""

    ids: list[int] = []
    for label in labels:
        encoded = tokenizer.encode(" " + label, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(
                f"Label {label!r} must map to a single token for logit scoring, got ids {encoded}"
            )
        ids.append(int(encoded[0]))
    return ids


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {device!r} but CUDA is not available")
    return device


def resolve_dtype(dtype: str, device: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype == "auto":
        return torch.bfloat16 if device.startswith("cuda") else torch.float32
    if dtype not in mapping:
        raise ValueError(
            f"Unsupported dtype {dtype!r}; expected one of {sorted(mapping)} or 'auto'"
        )
    chosen = mapping[dtype]
    # Half precision on CPU is slow/unsupported for some ops; fall back to float32 there.
    if not device.startswith("cuda") and chosen != torch.float32:
        return torch.float32
    return chosen


def load_tokenizer_and_model(
    model_cfg: ModelConfig, adapter_path: str | Path | None = None
) -> tuple[Any, Any, str, torch.dtype]:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = resolve_device(model_cfg.device)
    dtype = resolve_dtype(model_cfg.dtype, device)
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg.name, trust_remote_code=model_cfg.trust_remote_code
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg.name,
        dtype=dtype,
        trust_remote_code=model_cfg.trust_remote_code,
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.to(device)
    model.eval()
    return tokenizer, model, device, dtype


def score_label_logits(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    label_token_ids: list[int],
    batch_size: int,
    max_length: int,
    device: str,
) -> list[list[float]]:
    """Run the model on prompts and return softmax probabilities over labels."""

    if not prompts:
        return []
    all_probs: list[list[float]] = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            # Right-truncation would silently cut the sentence being classified (it sits at
            # the end of the prompt), so fail loudly instead of returning meaningless scores.
            lengths = tokenizer(batch, add_special_tokens=True, truncation=False)["input_ids"]
            longest = max(len(ids) for ids in lengths)
            if longest > max_length:
                raise ValueError(
                    f"Prompt of {longest} tokens exceeds max_length={max_length}; "
                    "raise model.max_length (truncation would drop the text to classify)."
                )
            encoded = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=True,
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            outputs = model(**encoded, use_cache=False)
            logits = outputs.logits
            last_idx = encoded["attention_mask"].sum(dim=-1) - 1
            rows = torch.arange(logits.size(0), device=logits.device)
            final_logits = logits[rows, last_idx]
            label_logits = final_logits[:, label_token_ids].float()
            probs = torch.softmax(label_logits, dim=-1)
            all_probs.extend(probs.cpu().tolist())
    return all_probs


class CausalLMClassifier:
    """Predicts sentiment by scoring label token logits at the end of the prompt."""

    def __init__(
        self,
        model_name: str,
        labels: tuple[str, ...] = LABELS,
        adapter_path: str | Path | None = None,
        device: str = "cpu",
        dtype: str = "float32",
        batch_size: int = 8,
        max_length: int = 512,
        few_shot: list[Example] | tuple[Example, ...] = (),
        name: str | None = None,
        trust_remote_code: bool = False,
    ) -> None:
        model_cfg = ModelConfig(
            name=model_name,
            max_length=max_length,
            dtype=dtype,
            device=device,
            trust_remote_code=trust_remote_code,
        )
        tokenizer, model, resolved_device, resolved_dtype = load_tokenizer_and_model(
            model_cfg, adapter_path=adapter_path
        )
        self.model = model
        self.tokenizer = tokenizer
        self.labels = labels
        self.label_token_ids = resolve_label_token_ids(tokenizer, labels)
        self.device = resolved_device
        self.dtype = resolved_dtype
        self.batch_size = batch_size
        self.max_length = max_length
        self.few_shot = list(few_shot)
        self.name = name or ("lora" if adapter_path else "prompting_baseline")

    def predict(self, texts: list[str]) -> list[Prediction]:
        prompts = [build_prompt(text, self.few_shot) for text in texts]
        probs = score_label_logits(
            self.model,
            self.tokenizer,
            prompts,
            self.label_token_ids,
            batch_size=self.batch_size,
            max_length=self.max_length,
            device=self.device,
        )
        predictions: list[Prediction] = []
        for prob_row in probs:
            best = max(range(len(self.labels)), key=lambda i: prob_row[i])
            predictions.append(
                Prediction(
                    label=self.labels[best],
                    probs={label: float(prob_row[i]) for i, label in enumerate(self.labels)},
                )
            )
        return predictions


def build_predictor(
    model_cfg: ModelConfig,
    inference_cfg: InferenceConfig,
    adapter_path: str | Path | None = None,
    few_shot: list[Example] | tuple[Example, ...] = (),
    name: str | None = None,
) -> CausalLMClassifier:
    return CausalLMClassifier(
        model_name=model_cfg.name,
        adapter_path=adapter_path,
        device=model_cfg.device,
        dtype=model_cfg.dtype,
        batch_size=inference_cfg.batch_size,
        max_length=model_cfg.max_length,
        few_shot=few_shot,
        name=name,
        trust_remote_code=model_cfg.trust_remote_code,
    )
