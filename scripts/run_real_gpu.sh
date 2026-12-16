#!/usr/bin/env bash
# Run the real Financial PhraseBank experiment (Qwen2.5-0.5B-Instruct + LoRA) on a CUDA GPU.
# Usage (from repo root, Colab/Kaggle terminal or local GPU machine):
#   bash scripts/run_real_gpu.sh
set -euo pipefail

cd "$(dirname "$0")/.."

if [ -x .venv/bin/python ]; then
  PY=".venv/bin/python"
else
  PY="${PYTHON:-python3}"
fi

echo "Using interpreter: ${PY}"
"${PY}" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

"${PY}" -m fin_lora.data --config configs/real_gpu.yaml
"${PY}" -m fin_lora.train --config configs/real_gpu.yaml
"${PY}" -m fin_lora.compare --config configs/real_gpu.yaml

echo "Done. Reports written to artifacts/real_gpu/reports/comparison.md"
