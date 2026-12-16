# fin-lora-extraction

LoRA fine-tuning of a small open LLM for **financial sentiment classification** (3 classes:
negative / neutral / positive) on Financial PhraseBank, compared against a prompting-only
baseline behind a shared model interface.

> **Status:** the full experiment (`configs/real_mps.yaml`, Qwen2.5-0.5B-Instruct + LoRA on
> Financial PhraseBank) has been run on an Apple M5 GPU (MPS). On the 339-sentence test set the
> LoRA model scores 0.979 accuracy / 0.975 macro-F1 versus 0.375 / 0.391 for a 3-shot prompting
> baseline (a weak baseline: below the 0.614 majority class). Details, commands and a recorded
> correction are in [docs/RESULTS.md](docs/RESULTS.md). The CPU smoke test (tiny model, synthetic
> fixture) is pipeline-validation evidence only.

## Problem statement

Financial news sentiment is a common fintech NLP task with a labelled, licence-bearing public
dataset (Financial PhraseBank, Malo et al. 2014). Two practical questions:

1. How far does an off-the-shelf small open instruct model get with a zero/few-shot prompt alone?
2. Does parameter-efficient LoRA fine-tuning improve accuracy and macro-F1, and at what cost in
   latency, training time and adapter size?

This repo implements both sides behind one interface so the comparison is reproducible and
runs end-to-end on CPU with a tiny model in CI, and with the real model on a Colab/Kaggle GPU.

## Task and dataset

- **Task:** 3-class sentence sentiment classification over Financial PhraseBank.
- **Source:** [`takala/financial_phrasebank`](https://huggingface.co/datasets/takala/financial_phrasebank),
  config `sentences_allagree` (2,264 sentences where all annotators agreed).
- **Licence:** **CC BY-NC-SA 3.0** (as declared on the dataset card metadata) — **non-commercial**
  use only, attribution required, share-alike. See [docs/DATASET.md](docs/DATASET.md). The raw
  dataset is downloaded at runtime and is not committed to this repo.
- **Splits:** fixed stratified 70/15/15 train/val/test with seed `42`, after dropping 5 duplicate
  sentences: 1,581 train / 339 validation / 339 test (see `docs/RESULTS.md` for measured counts).
- **Smoke fixture:** `data/smoke_dataset.csv` — 60 hand-written synthetic financial sentences
  (20 per class), committed for CPU/CI smoke tests only.

## Architecture

```
configs/*.yaml ──► fin_lora.config.load_config
                         │
        ┌────────────────┼─────────────────────────┐
        ▼                ▼                         ▼
 fin_lora.data    fin_lora.train            fin_lora.compare
 (HF/CSV loader,  (transformers + peft      (prompting baseline + LoRA adapter,
  fixed splits)    LoRA, MLflow tracking)    latency/cost, error analysis)
        │                │                         │
        │         artifacts/<exp>/adapter         ▼
        │         (weights + metadata)     artifacts/<exp>/reports/
        └────────────────────────────────  comparison.md, report.json,
                                           predictions_*.jsonl
```

- `src/fin_lora/models.py` — shared predictor interface (`CausalLMClassifier.predict` →
  `Prediction`). Both the prompting baseline and the LoRA adapter predict by scoring label-token
  logits at the end of a fixed prompt (fast, deterministic, no free-form generation parsing).
- `src/fin_lora/metrics.py` — accuracy, macro-F1, weighted-F1, per-class precision/recall/F1,
  confusion matrix, latency summary and cost calculation.
- `src/fin_lora/train.py` — configurable LoRA fine-tuning with completion-only loss (label token +
  EOS), linear warmup/linear decay schedule, MLflow parameter/metric/artifact logging.
- `src/fin_lora/compare.py` — generates the markdown + JSON comparison report and error analysis.
- `notebooks/colab_gpu_run.ipynb` and `scripts/run_real_gpu.sh` — real GPU run (Colab/Kaggle).
- `configs/smoke_cpu.yaml` — CPU-only tiny pipeline used by CI (`EleutherAI/pythia-14m`, fixture).
- `configs/real_gpu.yaml` — real experiment (`Qwen/Qwen2.5-0.5B-Instruct`, Financial PhraseBank).

## Quickstart

Requires Python 3.11 (`uv` recommended; see `Makefile`).

```bash
make setup        # creates .venv, installs pinned requirements.txt + editable package
make lint         # ruff
make test         # pytest (unit + tiny end-to-end pipeline test)
make smoke        # CPU pipeline: train -> compare on tiny model + synthetic fixture (~1 min)
make run          # alias for make smoke
```

The smoke run writes:
- `artifacts/smoke_cpu/adapter/` (LoRA adapter, tokenizer, `training_metadata.json`)
- `artifacts/smoke_cpu/reports/comparison.md`, `report.json`, `predictions_{baseline,lora}.jsonl`
- local MLflow tracking in `mlflow.db` (sqlite) and `mlartifacts/`

## Running the real experiment (GPU)

The real config uses `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0) on Financial PhraseBank with
3-shot prompting baseline vs LoRA (r=16, alpha=32, all attention + MLP projections, 3 epochs).

**Colab:** open `notebooks/colab_gpu_run.ipynb` in a GPU runtime (T4 is enough) from the repo root
and run all cells.

**Kaggle / any CUDA machine:**

```bash
make setup
bash scripts/run_real_gpu.sh
# equivalently:
# make data  CONFIG=configs/real_gpu.yaml
# make train CONFIG=configs/real_gpu.yaml
# make compare CONFIG=configs/real_gpu.yaml ADAPTER=artifacts/real_gpu/adapter
```

Outputs go to `artifacts/real_gpu/reports/comparison.md` and `report.json`. Record measured numbers
in `docs/RESULTS.md` together with the exact command, commit, seed and hardware. Do not quote
results from a failed or partial run.

Notes:
- `configs/real_gpu.yaml` assumes a CUDA GPU. On CPU, set `model.device: cpu` and
  `model.dtype: float32` first (slow but functional; verified with a reduced one-step sanity run).
- The cost estimate is `measured latency × hypothetical accelerator hourly rate`; edit
  `inference.gpu_hourly_usd` to your actual billed rate before quoting costs (the default 0.50
  USD/hour is an explicit placeholder assumption for a T4-class GPU).
- The baseline uses `prompt.n_shots: 3` examples selected deterministically and class-balanced from
  the train split; LoRA is evaluated with the zero-shot prompt (the prompt it was trained with).

## Configuration

YAML configs are validated into typed dataclasses (`src/fin_lora/config.py`);
unknown keys raise errors. Key fields: `seed`, `model` (`name`, `max_length`, `dtype`, `device`),
`data` (`source` hf/csv, `path`, `hf_name`, `hf_config`, split fractions, optional caps),
`lora` (`r`, `alpha`, `dropout`, `target_modules`), `training` (epochs, lr, batch size, grad accum,
`max_steps`, logging), `prompt.n_shots`, `inference` (`batch_size`, `gpu_hourly_usd`),
`tracking` (MLflow on/off, sqlite URI, experiment name), `output_dir`.

## Measured results

All measured numbers live in [docs/RESULTS.md](docs/RESULTS.md). Current state:

- **CPU smoke test only** (tiny `pythia-14m` + 60-sentence synthetic fixture, 9-example test set):
  both models score accuracy 0.333 / macro-F1 0.167 by predicting everything `negative` — this
  only proves the pipeline runs; it says nothing about real performance.
- **Real run (Apple M5 / MPS):** done, see [docs/RESULTS.md](docs/RESULTS.md). A CUDA GPU run via `configs/real_gpu.yaml` has not been performed.

## Testing and CI

- `pytest`: 29 tests covering config validation, dataset loading/splitting (including the real HF
  dataset loader), metric calculations, prompt/few-shot/label-token logic, loss masking, the
  evaluation harness, and an end-to-end tiny-model train → compare pipeline test.
- `ruff check .` with `E,F,I,W,UP,B` rules, 100-char line length.
- GitHub Actions CI (`.github/workflows/ci.yml`): pinned dependencies, lint, tests, then
  `make smoke` on CPU and uploads the smoke report.

## Docker

```bash
docker build -t fin-lora-extraction .
docker run --rm fin-lora-extraction        # runs `make smoke` inside the CPU image
```

The image installs the CPU-only PyTorch wheel plus pinned `requirements.txt`.

## Limitations

See [docs/LIMITATIONS.md](docs/LIMITATIONS.md): no real GPU run yet, noisy smoke metrics/latency,
single-token label scoring constraint, non-commercial dataset licence, class imbalance, single
seed, cost estimate caveats, and the naming mismatch (the task implemented is sentiment
classification rather than FinQA-style extraction).

## Repository layout

```
configs/            smoke_cpu.yaml, real_gpu.yaml
data/               smoke_dataset.csv (synthetic fixture); dataset downloaded under data/processed/
docs/               DATASET.md, RESULTS.md, LIMITATIONS.md
notebooks/          colab_gpu_run.ipynb
scripts/            run_real_gpu.sh
src/fin_lora/       config.py data.py metrics.py models.py train.py evaluate.py compare.py
tests/              pytest suite
Makefile Dockerfile pyproject.toml requirements.txt .github/workflows/ci.yml
```

## Design
See [docs/DESIGN.md](docs/DESIGN.md) for the high-level design and [docs/MASTER_PLAN.md](docs/MASTER_PLAN.md) for the plan.
