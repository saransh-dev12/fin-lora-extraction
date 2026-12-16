# High-level design

## Problem
Decide whether fine-tuning a small open model beats prompting for a financial text task, and at what accuracy, latency and cost.

## Pipeline
1. **Data**: public financial dataset with documented licence; fixed, seeded splits.
2. **Baseline**: prompting-only model behind a common interface.
3. **Fine-tuning**: Hugging Face transformers + peft LoRA, YAML-configured, MLflow-tracked.
4. **Evaluation**: accuracy, macro-F1, per-class metrics; latency and cost; error analysis.
5. **Reproducibility**: CPU-only tiny smoke config exercised in CI; GPU run via Colab/Kaggle script, clearly separated from smoke results.

## Stack
Python 3.11, PyTorch, Hugging Face transformers/peft/datasets, MLflow, Docker, pytest, ruff, GitHub Actions.
