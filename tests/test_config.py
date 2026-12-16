from pathlib import Path

import pytest

from fin_lora.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_load_smoke_config():
    cfg = load_config(ROOT / "configs" / "smoke_cpu.yaml")
    assert cfg.experiment == "smoke_cpu"
    assert cfg.seed == 42
    assert cfg.model.name == "EleutherAI/pythia-14m"
    assert cfg.data.source == "csv"
    assert cfg.lora.target_modules == ["query_key_value"]
    assert cfg.inference.gpu_hourly_usd == 0.0
    assert cfg.adapter_dir == Path("artifacts/smoke_cpu/adapter")


def test_load_real_config_has_no_absolute_paths():
    cfg = load_config(ROOT / "configs" / "real_gpu.yaml")
    assert cfg.seed == 42
    assert cfg.data.source == "hf"
    assert cfg.data.hf_name == "takala/financial_phrasebank"
    assert cfg.data.hf_config == "sentences_allagree"
    flat = cfg.flat_dict()
    assert not any("/Users/" in str(v) or "/home/" in str(v) for v in flat.values())


def test_flat_dict_flattens_lora_targets():
    cfg = load_config(ROOT / "configs" / "smoke_cpu.yaml")
    flat = cfg.flat_dict()
    assert flat["lora.target_modules"] == "query_key_value"
    assert flat["model.name"] == "EleutherAI/pythia-14m"


def test_missing_required_key(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("experiment: x\nseed: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required config key"):
        load_config(bad)


def test_unknown_section_key(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "experiment: x\nseed: 1\noutput_dir: out\nmodel:\n  name: m\n  bogus: 1\n"
        "data:\n  source: csv\n  path: p.csv\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown keys"):
        load_config(bad)


def test_invalid_split_fractions(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "experiment: x\nseed: 1\noutput_dir: out\nmodel:\n  name: m\n"
        "data:\n  source: csv\n  path: p.csv\n  val_frac: 0.6\n  test_frac: 0.6\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="val_frac and test_frac"):
        load_config(bad)
