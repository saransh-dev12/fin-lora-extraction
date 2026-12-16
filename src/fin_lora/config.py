"""Typed experiment configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str
    max_length: int = 256
    dtype: str = "float32"
    device: str = "cpu"
    trust_remote_code: bool = False


@dataclass
class DataConfig:
    source: str = "hf"  # "hf" or "csv"
    path: str | None = None  # path to CSV when source == "csv"
    hf_name: str = "takala/financial_phrasebank"
    hf_config: str = "sentences_allagree"
    val_frac: float = 0.15
    test_frac: float = 0.15
    max_train: int | None = None
    max_val: int | None = None
    max_test: int | None = None
    processed_dir: str = "data/processed"
    hf_cache_dir: str | None = None
    trust_remote_code: bool = True


@dataclass
class LoraSettings:
    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])


@dataclass
class TrainingConfig:
    epochs: int = 1
    lr: float = 2e-4
    batch_size: int = 4
    grad_accum: int = 1
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_steps: int | None = None
    logging_steps: int = 10
    max_grad_norm: float = 1.0


@dataclass
class PromptConfig:
    n_shots: int = 0


@dataclass
class InferenceConfig:
    batch_size: int = 8
    # Assumed accelerator rental price used ONLY to turn measured latency into a cost estimate.
    # 0.0 means no cost is claimed (local CPU smoke run).
    gpu_hourly_usd: float = 0.0


@dataclass
class TrackingConfig:
    enabled: bool = True
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment_name: str = "fin-lora-extraction"


@dataclass
class ExperimentConfig:
    experiment: str
    seed: int
    model: ModelConfig
    data: DataConfig
    output_dir: str
    lora: LoraSettings = field(default_factory=LoraSettings)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    adapter_dirname: str = "adapter"

    @property
    def adapter_dir(self) -> Path:
        return Path(self.output_dir) / self.adapter_dirname

    def flat_dict(self) -> dict[str, Any]:
        """Flatten nested config into scalar values suitable for logging."""

        def flatten(prefix: str, value: Any) -> dict[str, Any]:
            if isinstance(value, dict):
                out: dict[str, Any] = {}
                for key, item in value.items():
                    out.update(flatten(f"{prefix}.{key}" if prefix else key, item))
                return out
            if isinstance(value, list):
                return {prefix: ",".join(str(v) for v in value)}
            return {prefix: value}

        return flatten("", asdict(self))


def _build_dataclass(cls: type[Any], data: dict[str, Any], section: str) -> Any:
    if not isinstance(data, dict):
        raise ValueError(f"Config section '{section}' must be a mapping")
    valid = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    unknown = set(data) - valid
    if unknown:
        raise ValueError(f"Unknown keys in config section '{section}': {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an experiment YAML config."""

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must contain a YAML mapping")
    for key in ("experiment", "seed", "model", "data", "output_dir"):
        if key not in raw:
            raise ValueError(f"Missing required config key: {key}")
    cfg = ExperimentConfig(
        experiment=str(raw["experiment"]),
        seed=int(raw["seed"]),
        model=_build_dataclass(ModelConfig, raw["model"], "model"),
        data=_build_dataclass(DataConfig, raw.get("data", {}), "data"),
        output_dir=str(raw["output_dir"]),
        lora=_build_dataclass(LoraSettings, raw.get("lora", {}), "lora"),
        training=_build_dataclass(TrainingConfig, raw.get("training", {}), "training"),
        prompt=_build_dataclass(PromptConfig, raw.get("prompt", {}), "prompt"),
        inference=_build_dataclass(InferenceConfig, raw.get("inference", {}), "inference"),
        tracking=_build_dataclass(TrackingConfig, raw.get("tracking", {}), "tracking"),
    )
    if "adapter_dirname" in raw:
        cfg.adapter_dirname = str(raw["adapter_dirname"])
    total_eval = cfg.data.val_frac + cfg.data.test_frac
    if not (0.0 < cfg.data.val_frac < 1.0 and 0.0 < cfg.data.test_frac < 1.0 and total_eval < 1.0):
        raise ValueError("val_frac and test_frac must be in (0, 1) and sum to less than 1")
    return cfg
