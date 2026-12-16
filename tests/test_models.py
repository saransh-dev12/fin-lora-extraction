from pathlib import Path

import pytest

from fin_lora.data import Example, load_csv_examples
from fin_lora.evaluate import run_evaluation
from fin_lora.models import Prediction, build_prompt, resolve_label_token_ids, select_few_shot
from fin_lora.train import collate, encode_training_example

ROOT = Path(__file__).resolve().parents[1]
SMOKE_CSV = ROOT / "data" / "smoke_dataset.csv"


class FakeTokenizer:
    def __init__(self, mapping=None, eos_token_id=2):
        self.mapping = mapping or {}
        self.eos_token_id = eos_token_id
        self.unk_token_id = 999

    def encode(self, text, add_special_tokens=False):
        if text in self.mapping:
            return self.mapping[text]
        return [len(text) % 50 + 10]

    def __call__(self, text, add_special_tokens=True):
        if text in self.mapping:
            return {"input_ids": list(self.mapping[text])}
        tokens = text.split()
        return {"input_ids": [len(t) for t in tokens]}


def test_build_prompt_zero_shot():
    prompt = build_prompt("Profit rose 10%.")
    assert "negative, neutral, or positive" in prompt
    assert "Sentence: Profit rose 10%." in prompt
    assert prompt.endswith("Sentiment:")


def test_build_prompt_with_few_shot():
    shots = [Example("Revenue fell.", "negative"), Example("Board met.", "neutral")]
    prompt = build_prompt("Profit rose.", few_shot=shots)
    assert prompt.count("Sentence:") == 3
    assert "Sentiment: negative" in prompt
    assert "Sentiment: neutral" in prompt
    assert prompt.endswith("Sentiment:")


def test_select_few_shot_is_balanced_and_deterministic():
    examples = load_csv_examples(SMOKE_CSV)
    shots = select_few_shot(examples, 3)
    assert [ex.label for ex in shots] == ["negative", "neutral", "positive"]
    again = select_few_shot(list(reversed(examples)), 3)
    assert shots == again
    assert select_few_shot(examples, 0) == []
    assert len(select_few_shot(examples, 6)) == 6
    with pytest.raises(ValueError, match="exceeds"):
        select_few_shot(examples, 100)


def test_resolve_label_token_ids():
    tokenizer = FakeTokenizer(mapping={" negative": [11], " neutral": [22], " positive": [33]})
    assert resolve_label_token_ids(tokenizer) == [11, 22, 33]
    bad = FakeTokenizer(mapping={" negative": [11, 12], " neutral": [22], " positive": [33]})
    with pytest.raises(ValueError, match="single token"):
        resolve_label_token_ids(bad)


def test_encode_training_example_masks_prompt():
    tokenizer = FakeTokenizer(
        mapping={" negative": [11]},
    )
    # FakeTokenizer.__call__ maps words to their lengths as ids
    input_ids, labels = encode_training_example(tokenizer, "profit rose", "negative", 64)
    assert labels.count(-100) == len(labels) - 2  # label token + eos
    assert labels[-2] == 11
    assert labels[-1] == tokenizer.eos_token_id
    assert input_ids[-2] == 11


def test_encode_training_example_truncates_keeping_answer():
    tokenizer = FakeTokenizer(mapping={" positive": [33]})
    long_text = " ".join(["word"] * 50)
    input_ids, labels = encode_training_example(tokenizer, long_text, "positive", 10)
    assert len(input_ids) == 10
    assert labels[-2] == 33
    assert labels[-1] == tokenizer.eos_token_id
    # early positions are prompt (masked) unless truncated entirely
    assert labels[-3] == -100


def test_collate_pads_right():
    batch = collate([([1, 2, 3], [-100, 4, 5]), ([6, 7], [-100, 8])], pad_token_id=0)
    assert batch["input_ids"].tolist() == [[1, 2, 3], [6, 7, 0]]
    assert batch["labels"].tolist() == [[-100, 4, 5], [-100, 8, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]


class DummyPredictor:
    name = "dummy"

    def predict(self, texts):
        return [
            Prediction(label="positive" if "rose" in t else "negative", probs={"positive": 0.9})
            for t in texts
        ]


def test_run_evaluation_harness():
    examples = [
        Example("Profit rose.", "positive"),
        Example("Loss widened.", "negative"),
        Example("Profit fell.", "positive"),
    ]
    result = run_evaluation(DummyPredictor(), examples, batch_size=2)
    assert result["predictor"] == "dummy"
    assert result["metrics"]["n"] == 3
    assert result["metrics"]["accuracy"] == pytest.approx(2 / 3)
    assert len(result["errors"]) == 1
    assert result["errors"][0]["text"] == "Profit fell."
    assert result["latency"]["n"] == 3
    assert result["latency"]["mean_ms_per_sample"] >= 0
    with pytest.raises(ValueError, match="No evaluation"):
        run_evaluation(DummyPredictor(), [], batch_size=2)
