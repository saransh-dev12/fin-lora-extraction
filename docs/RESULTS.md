# Results

Only measured numbers are recorded here, each with the exact command, seed and environment.

## Real experiment: Qwen2.5-0.5B-Instruct + LoRA on Financial PhraseBank (Apple M5, MPS)
Hardware: Apple M5 laptop GPU (MPS), 16 GB unified memory, float32. Seed `42`. Dataset:
`takala/financial_phrasebank` / `sentences_allagree` (1,581 train / 339 validation / 339 test).

Commands (artifacts are git-ignored; rerun to regenerate):
```
python -m fin_lora.train   --config configs/real_mps.yaml        # max_length 96, batch 2 x accum 8
python -m fin_lora.compare --config configs/real_mps_eval.yaml \
       --adapter artifacts/real_mps/adapter --out artifacts/real_mps/reports   # max_length 512
```
Training: 297 steps (3 epochs), 611 s, 8,798,208 trainable parameters (1.75%).

### Test set (n = 339)
| model | accuracy | macro-F1 | weighted-F1 | negative F1 | neutral F1 | positive F1 |
|---|---|---|---|---|---|---|
| prompting baseline (3-shot) | 0.375 | 0.391 | 0.253 | 0.619 | 0.083 | 0.472 |
| LoRA fine-tuned | 0.979 | 0.975 | 0.979 | 0.978 | 0.988 | 0.959 |

Majority-class reference accuracy (always "neutral"): 208/339 = 0.614. The 3-shot baseline is
therefore *below* the trivial majority class; a 0.5B instruct model scored by label logits is a
weak prompting baseline, and larger models or better prompts would narrow the gap. The comparison
is "LoRA vs. this specific baseline", not LoRA vs. the best possible prompting.

Latency (mean ms/sample, MPS, no warm-up, batch 8): baseline 238.5 (long few-shot prompts),
LoRA 87.4 (short zero-shot prompts). Dollar-cost figures in the generated report use a
hypothetical $0.50/h rate and are not claimed.

Validation accuracy after training: 0.941 (macro-F1 0.918).

### Correction recorded for transparency
A first comparison run used `max_length: 96` for evaluation, which truncated the end of the 3-shot
prompt (where the sentence to classify sits). The baseline then predicted "negative" for all 339
sentences (accuracy 0.133). That report was invalid and is discarded. The scorer now raises an
error if a prompt exceeds `max_length` (`tests/test_truncation_guard.py`), and the numbers above
come from the rerun with `max_length: 512`. The LoRA numbers differ slightly between the two runs
(0.971 vs 0.979 accuracy) because of batch padding numerics; the rerun's numbers are reported.

## Dataset split statistics (measured with the real config)

Command: `make data CONFIG=configs/real_gpu.yaml` (equivalently
`python -m fin_lora.data --config configs/real_gpu.yaml`), seed `42`, dataset
`takala/financial_phrasebank` / `sentences_allagree` (CC BY-NC-SA 3.0).

- Raw examples: 2,264; duplicate sentences dropped: 5 → 2,259 unique examples.
- Train: 1,581 (negative 212, neutral 970, positive 399)
- Validation: 339 (negative 46, neutral 208, positive 85)
- Test: 339 (negative 45, neutral 208, positive 86)

These are loader statistics, not model results.

## CPU smoke test (pipeline validation only)

> **Warning:** this is a smoke test of a tiny 14M-parameter model on a 60-sentence synthetic fixture
> with only 9 test examples. Both models collapse to predicting `negative`. These numbers validate
> that the train → evaluate → compare pipeline works; they are **not** evidence of fine-tuning
> quality or of any difference between prompting and LoRA.

- **Date:** 2026-12-16 (local)
- **Code state:** commit `3a3b86d` (the run used identical source; only Dockerfile pip retry flags
  and documentation were changed afterwards)
- **Command:** `make smoke`, which runs
  `python -m fin_lora.train --config configs/smoke_cpu.yaml` and
  `python -m fin_lora.compare --config configs/smoke_cpu.yaml --adapter artifacts/smoke_cpu/adapter --out artifacts/smoke_cpu/reports`
- **Seed:** `42`
- **Model:** `EleutherAI/pythia-14m` (Apache-2.0), CPU, float32
- **Data:** `data/smoke_dataset.csv`, 60 synthetic sentences (20/class), stratified split
  train=42 / validation=9 / test=9 (14/14/14, 3/3/3, 3/3/3)
- **LoRA:** r=4, alpha=8, dropout=0.05, target `query_key_value`, 3 epochs, 33 optimizer steps,
  lr=3e-4, batch size 4, grad accumulation 1; trainable params 12,288 / 14,080,000 (0.087%)
- **Environment:** macOS arm64 (Apple M5, CPU), Python 3.11.15, torch 2.15.0, transformers 4.57.6,
  peft 0.22.0, datasets 3.6.0, scikit-learn 1.9.1, mlflow 3.18.1
- **MLflow:** local sqlite `mlflow.db`, experiment `fin-lora-extraction-smoke`, run id
  `aee3ce8a39d04645805d6be0164c1819` (status FINISHED; artifacts logged)

### Test-set metrics (n=9)

| model | accuracy | macro-F1 | weighted-F1 | negative F1 | neutral F1 | positive F1 |
|---|---|---|---|---|---|---|
| prompting_baseline (3-shot) | 0.333 | 0.167 | 0.167 | 0.500 | 0.000 | 0.000 |
| lora_finetuned | 0.333 | 0.167 | 0.167 | 0.500 | 0.000 | 0.000 |

Per-class, both models: negative precision 0.333 / recall 1.000 / F1 0.500 (support 3);
neutral and positive precision/recall/F1 all 0.000 (support 3 each).

### Latency / cost / training

| model | mean ms/sample | p50 ms/sample | p95 ms/sample | est. cost / 1k (USD) |
|---|---|---|---|---|
| prompting_baseline | 14.06 | 13.34 | 15.52 | 0.0000 |
| lora_finetuned | 3.05 | 3.49 | 3.53 | 0.0000 |

- Latency excludes model loading, uses batch wall-clock / batch size, no warmup; with 9 examples
  and a tiny model these timings are dominated by noise and prompt length (the 3-shot baseline
  prompt is longer). Do not extrapolate.
- Cost assumption for smoke: `gpu_hourly_usd: 0.0` and CPU execution → no cost claimed ($0.0000).
- LoRA adapter weights: 0.048 MiB on disk (`adapter_model.safetensors`, 50,840 bytes); whole
  adapter directory including tokenizer and metadata: 3.460 MiB.
- Latency numbers are wall-clock measurements and will vary between runs.
- Training: 1.09 s on CPU (33 steps); final train loss 4.956; epoch-average losses
  [8.700, 4.292, 1.875]; validation accuracy 0.333, validation macro-F1 0.167.

### Error analysis (smoke)

- Both models misclassified 6/9 test examples: all 3 `positive` examples and all 3 `neutral`
  examples were predicted `negative` (confusion pairs: positive→negative ×3, neutral→negative ×3).
- Predicted probabilities for the wrong class were ~0.53–0.66; with an untrained-style 14M base
  model these outputs carry no useful signal.
