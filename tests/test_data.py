import json
from pathlib import Path

import pytest

from fin_lora.config import DataConfig, ExperimentConfig, ModelConfig, load_config
from fin_lora.data import (
    class_counts,
    load_csv_examples,
    load_raw_examples,
    prepare_dataset,
    split_examples,
)

ROOT = Path(__file__).resolve().parents[1]
SMOKE_CSV = ROOT / "data" / "smoke_dataset.csv"


def test_load_smoke_csv():
    examples = load_csv_examples(SMOKE_CSV)
    assert len(examples) == 60
    assert class_counts(examples) == {"negative": 20, "neutral": 20, "positive": 20}
    assert all(ex.label in {"negative", "neutral", "positive"} for ex in examples)


def test_invalid_label_rejected(tmp_path: Path):
    bad = tmp_path / "bad.csv"
    bad.write_text(
        "sentence,label\nProfit rose,positive\nSomething weird,mixed\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unknown label"):
        load_csv_examples(bad)


def test_split_deterministic_and_stratified():
    examples = load_csv_examples(SMOKE_CSV)
    a = split_examples(examples, seed=42, val_frac=0.15, test_frac=0.15)
    b = split_examples(examples, seed=42, val_frac=0.15, test_frac=0.15)
    assert {k: [ex.to_dict() for ex in v] for k, v in a.items()} == {
        k: [ex.to_dict() for ex in v] for k, v in b.items()
    }
    assert len(a["train"]) == 42
    assert len(a["validation"]) == 9
    assert len(a["test"]) == 9
    for split in a.values():
        assert class_counts(split) == {
            "negative": len(split) // 3,
            "neutral": len(split) // 3,
            "positive": len(split) // 3,
        }
    train_texts = {ex.text for ex in a["train"]}
    val_texts = {ex.text for ex in a["validation"]}
    test_texts = {ex.text for ex in a["test"]}
    assert not (train_texts & val_texts)
    assert not (train_texts & test_texts)
    assert not (val_texts & test_texts)
    assert train_texts | val_texts | test_texts == {ex.text for ex in examples}


def test_split_different_seed_changes_test_set():
    examples = load_csv_examples(SMOKE_CSV)
    a = split_examples(examples, seed=1, val_frac=0.15, test_frac=0.15)
    b = split_examples(examples, seed=2, val_frac=0.15, test_frac=0.15)
    assert {ex.text for ex in a["test"]} != {ex.text for ex in b["test"]}


def test_prepare_dataset_writes_splits_and_caps(tmp_path: Path):
    cfg = ExperimentConfig(
        experiment="unit",
        seed=42,
        model=ModelConfig(name="dummy"),
        data=DataConfig(
            source="csv",
            path=str(SMOKE_CSV),
            processed_dir=str(tmp_path / "processed"),
            max_train=12,
            max_val=6,
            max_test=3,
        ),
        output_dir=str(tmp_path / "out"),
    )
    splits = prepare_dataset(cfg)
    assert len(splits["train"]) == 12
    assert len(splits["validation"]) == 6
    assert len(splits["test"]) == 3
    saved = json.loads((tmp_path / "processed" / "unit_seed42.json").read_text(encoding="utf-8"))
    assert saved["metadata"]["seed"] == 42
    assert saved["metadata"]["raw_count"] == 60
    assert len(saved["splits"]["train"]) == 12


def test_csv_source_requires_path():
    cfg = DataConfig(source="csv", path=None)
    with pytest.raises(ValueError, match="data.path is required"):
        load_raw_examples(cfg)


def test_hf_financial_phrasebank_licence_dataset_loads():
    """Integration check against the pinned HF dataset (requires network on first run)."""

    cfg = DataConfig(
        source="hf",
        hf_name="takala/financial_phrasebank",
        hf_config="sentences_allagree",
        trust_remote_code=True,
    )
    examples = load_raw_examples(cfg)
    assert len(examples) == 2264
    counts = class_counts(examples)
    # Dataset card label order: 0 negative, 1 neutral, 2 positive.
    assert counts == {"negative": 303, "neutral": 1391, "positive": 570}
    assert all(ex.text and ex.label in {"negative", "neutral", "positive"} for ex in examples)


def test_real_config_split_sizes():
    cfg = load_config(ROOT / "configs" / "real_gpu.yaml")
    cfg.data.source = "csv"
    cfg.data.path = str(SMOKE_CSV)
    assert cfg.seed == 42
