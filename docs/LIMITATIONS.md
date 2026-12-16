# Limitations

## 1. The real GPU experiment has not been run in this repo state
- The build machine (Apple M5, macOS arm64) has no CUDA GPU and Docker/Colab GPU runs were not
  available to this builder. `configs/real_gpu.yaml` was therefore **not** executed at full scale.
- Only the CPU smoke test (`configs/smoke_cpu.yaml`) has measured numbers, and those numbers are
  pipeline-validation only: a 14M-parameter model on 9 synthetic test examples collapsed to
  predicting one class. No performance claim about Qwen2.5-0.5B-Instruct, Financial PhraseBank,
  prompting vs LoRA effectiveness, GPU latency, or cloud cost is supported yet.

## 2. Task naming vs implementation
- The repo is named `fin-lora-extraction`, but the implemented task is 3-class financial sentence
  **sentiment classification** on Financial PhraseBank (allowed as an example task in the plan),
  not FinQA-style numerical extraction. No extraction/QA dataset or span-extraction metric is
  implemented.

## 3. Dataset limitations
- Licence is **CC BY-NC-SA 3.0 (non-commercial)**; results/models derived from it inherit
  share-alike/non-commercial constraints and this is not suitable for commercial deployment
  without re-licensing or a different dataset.
- `sentences_allagree` is small (2,259 unique sentences) and class-imbalanced (neutral ≈ 61.4%);
  accuracy can be misleading, hence macro-F1 is reported alongside accuracy.
- Single English-language dataset, 2014-era financial news style, possible annotation and domain
  bias; no out-of-distribution or temporal validation.
- 5 duplicate sentences were dropped without manual review of near-duplicates.

## 4. Method limitations
- Label prediction uses single-token logit scoring over `negative`/`neutral`/`positive`. This
  constrains label words to single tokens for the tokenizer (verified for pythia-14m and
  Qwen2.5-0.5B-Instruct tokenizers; other tokenizers raise a clear error) and is a simplification
  compared to free-form generation + parsing.
- Prompting baseline uses 3 class-balanced few-shot examples from the train split; LoRA uses a
  zero-shot prompt at inference (the prompt it was fine-tuned on). The comparison is not
  compute-matched and no prompt engineering sweep was performed. Few-shot examples add prompt
  tokens, which also increases baseline latency.
- LoRA hyperparameters are a single reasonable setting, not tuned; single seed (42), no repeated
  seeds / confidence intervals / significance tests. Real-run results will be a single-run point
  estimate.
- Training uses a simple manual PyTorch loop without gradient checkpointing, mixed-precision
  autocast, distributed training, or early stopping. `float16` is requested on GPU via
  `from_pretrained(dtype=...)`; no `torch.autocast` is used. On CPU, half precision falls back to
  float32 automatically.
- MLflow tracking uses a local sqlite database only; no remote tracking server, model registry
  promotion, or experiment comparison UI workflow was tested beyond local logging.

## 5. Measurement limitations
- Latency in the smoke run is measured on CPU with 9 samples, 3 batches, no warmup, excluding model
  loading, and is noisy (baseline vs adapter differences are dominated by prompt length and
  first-call overhead). It is not representative of GPU throughput or production serving.
- Cost per 1k predictions = measured latency × a hypothetical hourly accelerator rental rate
  (`inference.gpu_hourly_usd`). It excludes model download/loading, overheads, retries, storage,
  and does not reflect any actual bill. Smoke config uses rate 0.0, so no cost is claimed.
- LoRA adapter "weights size" is the safetensors file on disk; merge-into-base inference and
  quantised serving are not benchmarked.

## 6. Engineering / environment limitations
- The HF dataset script requires `trust_remote_code=True` and pins `datasets==3.6.0`; newer
  `datasets` majors that drop script support would break the real config loader unless migrated to
  a parquet mirror.
- PEFT 0.22.0 emits a FutureWarning about Transformers < 5.6 with transformers 4.57.6; functional
  but the dependency pair should be upgraded together in a future lock refresh.
- The Docker image build downloads large ML wheels; network reliability affects build time.
- Repo does not include a deployed API/service (out of scope for the plan's M1–M4) or model card.
