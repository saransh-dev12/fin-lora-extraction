# Dataset

## Financial PhraseBank

- **Source:** Hugging Face Hub [`takala/financial_phrasebank`](https://huggingface.co/datasets/takala/financial_phrasebank),
  loaded with `datasets` config `sentences_allagree`.
- **Licence:** **CC BY-NC-SA 3.0** (`cc-by-nc-sa-3.0` in the dataset card metadata). This means
  non-commercial use only, attribution to the dataset authors, and share-alike for derivatives.
  Check the licence yourself before any use beyond research/portfolio evaluation.
- **Citation:** P. Malo, A. Sinha, P. Korhonen, J. Wallenius, P. Takala (2014),
  "Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts",
  *Journal of the American Society for Information Science and Technology* 65(4):782–796.
- **Labels:** integer ids map to `0 = negative`, `1 = neutral`, `2 = positive`
  (order taken from the dataset features).
- **Config chosen:** `sentences_allagree` (2,264 sentences where all annotators agreed), selected
  over `sentences_75agree` / `sentences_66agree` for cleaner labels at the cost of size.
- **Loader requirement:** the Hub repo ships a Python loading script, so `load_dataset` is called
  with `trust_remote_code=True`. `requirements.txt` pins `datasets==3.6.0`, which supports dataset
  scripts. Review the pinned script/runtime before running in a restricted environment.
- **Preprocessing:** sentences with no exact duplicate text are kept (5 duplicate rows dropped:
  2,264 → 2,259); no other text normalisation.
- **Splits:** fixed stratified 70/15/15 split with seed `42` (`train_test_split` twice, stratified
  by label). Measured result with `configs/real_gpu.yaml`:
  train 1,581 (negative 212, neutral 970, positive 399),
  validation 339 (negative 46, neutral 208, positive 85),
  test 339 (negative 45, neutral 208, positive 86).
  The split is saved to `artifacts/real_gpu/processed/real_gpu_seed42.json`.
- **Redistribution:** raw dataset files are not committed to this repository; they are downloaded
  on demand. Processed splits are git-ignored.

## Synthetic smoke fixture

`data/smoke_dataset.csv` contains 60 original synthetic financial sentences (20 negative, 20
neutral, 20 positive) written for this repository to exercise the CPU/CI smoke pipeline. It is not
derived from Financial PhraseBank and contains no personal data. It is split with the same
stratified loader and seed 42 (42 train / 9 validation / 9 test).

## Models

- **Smoke:** `EleutherAI/pythia-14m` — Apache-2.0.
- **Real GPU config:** `Qwen/Qwen2.5-0.5B-Instruct` — Apache-2.0.

Model weights are downloaded from Hugging Face Hub at runtime and cached outside the repo
(`HF_HOME`).
