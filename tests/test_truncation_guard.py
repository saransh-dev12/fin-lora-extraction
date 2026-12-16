import pytest

from fin_lora.models import score_label_logits


class _FakeTokenizer:
    def __call__(self, batch, **kwargs):
        return {"input_ids": [[1, 2, 3, 4, 5] for _ in batch]}


def test_overlong_prompt_raises_instead_of_truncating():
    with pytest.raises(ValueError, match="exceeds max_length"):
        score_label_logits(
            model=None,
            tokenizer=_FakeTokenizer(),
            prompts=["a"],
            label_token_ids=[0, 1, 2],
            batch_size=1,
            max_length=3,
            device="cpu",
        )
