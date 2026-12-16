"""Dataset loading, fixed stratified splits and persistence."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from sklearn.model_selection import train_test_split

from fin_lora import LABELS
from fin_lora.config import DataConfig, ExperimentConfig


@dataclass(frozen=True)
class Example:
    text: str
    label: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _validate_label(label: str) -> str:
    if label not in LABELS:
        raise ValueError(f"Unknown label {label!r}; expected one of {LABELS}")
    return label


def load_csv_examples(path: str | Path) -> list[Example]:
    """Load examples from a CSV with `sentence` (or `text`) and `label` columns."""

    examples: list[Example] = []
    with Path(path).open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = set(reader.fieldnames or [])
        text_col = "sentence" if "sentence" in fields else "text" if "text" in fields else None
        if text_col is None or "label" not in fields:
            raise ValueError(
                f"CSV {path} must have a 'sentence'/'text' column and a 'label' column"
            )
        for row in reader:
            text = (row[text_col] or "").strip()
            label = (row["label"] or "").strip().lower()
            if not text:
                raise ValueError(f"Empty sentence in {path}")
            examples.append(Example(text=text, label=_validate_label(label)))
    if not examples:
        raise ValueError(f"No examples found in {path}")
    return examples


def load_hf_examples(data_cfg: DataConfig) -> list[Example]:
    """Load Financial PhraseBank (or another HF dataset) with columns sentence/label."""

    from datasets import load_dataset

    kwargs: dict[str, Any] = {"trust_remote_code": data_cfg.trust_remote_code}
    if data_cfg.hf_cache_dir:
        kwargs["cache_dir"] = data_cfg.hf_cache_dir
    dataset = load_dataset(data_cfg.hf_name, data_cfg.hf_config, **kwargs)
    split = dataset["train"] if "train" in dataset else dataset[list(dataset.keys())[0]]

    label_names: dict[int, str] | None = None
    label_feature = split.features.get("label")
    if label_feature is not None and hasattr(label_feature, "names"):
        label_names = dict(enumerate(label_feature.names))

    examples: list[Example] = []
    for row in split:
        text = str(row["sentence"]).strip()
        raw_label = row["label"]
        if isinstance(raw_label, int) and label_names is not None:
            label = label_names[raw_label]
        else:
            label = str(raw_label).lower()
        examples.append(Example(text=text, label=_validate_label(label)))
    return examples


def load_raw_examples(data_cfg: DataConfig) -> list[Example]:
    if data_cfg.source == "csv":
        if not data_cfg.path:
            raise ValueError("data.path is required when data.source == 'csv'")
        return load_csv_examples(data_cfg.path)
    if data_cfg.source == "hf":
        return load_hf_examples(data_cfg)
    raise ValueError(f"Unsupported data.source: {data_cfg.source!r}")


def split_examples(
    examples: list[Example],
    seed: int,
    val_frac: float,
    test_frac: float,
) -> dict[str, list[Example]]:
    """Deterministic stratified train/val/test split keyed by example text."""

    texts = [ex.text for ex in examples]
    labels = [ex.label for ex in examples]
    if len(set(texts)) != len(texts):
        # Keep the first occurrence so sort key is unique and stable.
        seen: set[str] = set()
        unique: list[Example] = []
        for ex in examples:
            if ex.text not in seen:
                seen.add(ex.text)
                unique.append(ex)
        examples = unique
        texts = [ex.text for ex in examples]
        labels = [ex.label for ex in examples]

    keys = [f"{label}::{text}" for label, text in zip(labels, texts, strict=True)]
    label_counts = Counter(labels)
    if min(label_counts.values()) < 2:
        raise ValueError(
            f"Need at least 2 examples per class for stratified splits, got {dict(label_counts)}"
        )

    train_val_keys, test_keys = train_test_split(
        keys, test_size=test_frac, random_state=seed, stratify=labels, shuffle=True
    )
    train_val_labels = [key.split("::", 1)[0] for key in train_val_keys]
    relative_val = val_frac / (1.0 - test_frac)
    train_keys, val_keys = train_test_split(
        train_val_keys,
        test_size=relative_val,
        random_state=seed,
        stratify=train_val_labels,
        shuffle=True,
    )
    by_key = {f"{ex.label}::{ex.text}": ex for ex in examples}
    return {
        "train": [by_key[k] for k in train_keys],
        "validation": [by_key[k] for k in val_keys],
        "test": [by_key[k] for k in test_keys],
    }


def _cap(examples: list[Example], limit: int | None) -> list[Example]:
    if limit is None:
        return examples
    return examples[:limit]


def class_counts(examples: list[Example]) -> dict[str, int]:
    counts = Counter(ex.label for ex in examples)
    return {label: counts.get(label, 0) for label in LABELS}


def prepare_dataset(cfg: ExperimentConfig, save: bool = True) -> dict[str, list[Example]]:
    """Load raw data, split deterministically with cfg.seed, optionally persist splits."""

    raw = load_raw_examples(cfg.data)
    splits = split_examples(
        raw, seed=cfg.seed, val_frac=cfg.data.val_frac, test_frac=cfg.data.test_frac
    )
    splits["train"] = _cap(splits["train"], cfg.data.max_train)
    splits["validation"] = _cap(splits["validation"], cfg.data.max_val)
    splits["test"] = _cap(splits["test"], cfg.data.max_test)

    if save:
        processed_dir = Path(cfg.data.processed_dir)
        processed_dir.mkdir(parents=True, exist_ok=True)
        out_path = processed_dir / f"{cfg.experiment}_seed{cfg.seed}.json"
        payload = {
            "metadata": {
                "experiment": cfg.experiment,
                "source": cfg.data.source,
                "hf_name": cfg.data.hf_name if cfg.data.source == "hf" else None,
                "hf_config": cfg.data.hf_config if cfg.data.source == "hf" else None,
                "path": cfg.data.path if cfg.data.source == "csv" else None,
                "seed": cfg.seed,
                "val_frac": cfg.data.val_frac,
                "test_frac": cfg.data.test_frac,
                "raw_count": len(raw),
                "class_counts": {name: class_counts(items) for name, items in splits.items()},
            },
            "splits": {name: [ex.to_dict() for ex in items] for name, items in splits.items()},
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return splits


def main() -> None:
    import argparse

    from fin_lora.config import load_config

    parser = argparse.ArgumentParser(description="Download and split the configured dataset")
    parser.add_argument("--config", required=True, help="Path to experiment YAML")
    args = parser.parse_args()
    cfg = load_config(args.config)
    splits = prepare_dataset(cfg)
    for name, items in splits.items():
        print(f"{name}: {len(items)} examples {class_counts(items)}")


if __name__ == "__main__":
    main()
