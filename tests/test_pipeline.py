"""End-to-end CPU pipeline test (tiny model + synthetic smoke fixture)."""

import json
from pathlib import Path

import yaml

from fin_lora.compare import render_markdown, run_compare
from fin_lora.config import load_config
from fin_lora.train import train_experiment

ROOT = Path(__file__).resolve().parents[1]


def test_train_and_compare_smoke(tmp_path: Path):
    raw = yaml.safe_load((ROOT / "configs" / "smoke_cpu.yaml").read_text(encoding="utf-8"))
    raw["output_dir"] = str(tmp_path / "out")
    raw["data"]["path"] = str(ROOT / "data" / "smoke_dataset.csv")
    raw["data"]["processed_dir"] = str(tmp_path / "processed")
    raw["tracking"]["enabled"] = False
    raw["training"]["epochs"] = 1
    raw["training"]["max_steps"] = 2
    raw["training"]["logging_steps"] = 1
    config_path = tmp_path / "smoke_test.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    cfg = load_config(config_path)
    metadata = train_experiment(cfg)
    assert metadata["steps"] == 2
    assert metadata["trainable_params"] > 0
    assert metadata["trainable_params"] < metadata["total_params"]
    assert (cfg.adapter_dir / "adapter_config.json").exists()
    assert (cfg.adapter_dir / "training_metadata.json").exists()
    assert 0.0 <= metadata["val_accuracy"] <= 1.0
    assert 0.0 <= metadata["val_macro_f1"] <= 1.0

    out_dir = tmp_path / "reports"
    result = run_compare(cfg, cfg.adapter_dir, out_dir)
    report = result["report"]
    assert report["split_sizes"] == {"train": 42, "validation": 9, "test": 9}
    assert report["prompting_baseline"]["metrics"]["n"] == 9
    assert report["lora_finetuned"]["metrics"]["n"] == 9
    assert 0.0 <= report["prompting_baseline"]["metrics"]["accuracy"] <= 1.0
    assert 0.0 <= report["lora_finetuned"]["metrics"]["macro_f1"] <= 1.0
    assert report["cost_assumption"]["gpu_hourly_usd"] == 0.0
    assert report["lora_finetuned"]["cost_per_1k_usd"] == 0.0
    assert report["lora_finetuned"]["adapter_size"]["weights_mib"] > 0

    saved = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert saved["experiment"] == "smoke_cpu"
    baseline_lines = (
        (out_dir / "predictions_baseline.jsonl").read_text(encoding="utf-8").splitlines()
    )
    lora_lines = (out_dir / "predictions_lora.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(baseline_lines) == 9
    assert len(lora_lines) == 9
    md = render_markdown(report, result["baseline_result"], result["lora_result"], "cfg.yaml")
    assert "prompting_baseline" in md
    assert "lora_finetuned" in md
    assert "Error analysis" in md
