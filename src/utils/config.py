"""
Configuration loading and validation.

Reads YAML configuration files and provides typed access to all
training parameters (model architecture, FSDP, FP8, etc.).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml
import torch


@dataclass
class ModelConfig:
    """Model architecture parameters."""

    num_heads: int = 16
    head_dim: int = 128
    num_layers: int = 3
    layer_type: str = "transformerlayer"

    @property
    def hidden_size(self) -> int:
        return self.num_heads * self.head_dim


@dataclass
class TrainingConfig:
    """Training loop parameters."""

    batch_size: int = 32
    seq_length: int = 1048
    num_iters: int = 5
    learning_rate: float = 0.0001
    seed: int = 1234
    dtype: str = "bf16"

    @property
    def torch_dtype(self) -> torch.dtype:
        type_map = {
            "fp32": torch.float32,
            "float32": torch.float32,
            "fp16": torch.float16,
            "float16": torch.float16,
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
        }
        key = self.dtype.lower()
        if key not in type_map:
            raise ValueError(
                f"Unsupported dtype '{self.dtype}'. Choose from: {list(type_map.keys())}"
            )
        return type_map[key]


@dataclass
class FP8Config:
    """FP8 precision configuration."""

    enabled: bool = True
    format: str = "hybrid"
    amax_history_len: int = 32
    amax_compute_algo: str = "max"


@dataclass
class FSDPConfig:
    """FSDP wrapping parameters."""

    defer_init: bool = True
    te_fsdp: bool = True
    mixed_precision: bool = True


@dataclass
class CheckpointConfig:
    """Activation checkpointing parameters."""

    enabled: bool = False
    layer_type: str = "transformerlayer"


@dataclass
class ProfilingConfig:
    """Memory profiling configuration."""

    memory: bool = False
    output_file: Optional[str] = None


@dataclass
class LoggingConfig:
    """Logging configuration."""

    verbose: bool = False


@dataclass
class Config:
    """Top-level configuration combining all sub-configs."""

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    fp8: FP8Config = field(default_factory=FP8Config)
    fsdp: FSDPConfig = field(default_factory=FSDPConfig)
    checkpointing: CheckpointConfig = field(default_factory=CheckpointConfig)
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to a YAML config file. If None, returns defaults.

    Returns:
        A fully populated Config dataclass.
    """
    if config_path is None:
        return Config()

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}

    cfg = Config()
    if "model" in raw:
        cfg.model = ModelConfig(**raw["model"])
    if "training" in raw:
        cfg.training = TrainingConfig(**raw["training"])
    if "fp8" in raw:
        cfg.fp8 = FP8Config(**raw["fp8"])
    if "fsdp" in raw:
        cfg.fsdp = FSDPConfig(**raw["fsdp"])
    if "checkpointing" in raw:
        cfg.checkpointing = CheckpointConfig(**raw["checkpointing"])
    if "profiling" in raw:
        cfg.profiling = ProfilingConfig(**raw["profiling"])
    if "logging" in raw:
        cfg.logging = LoggingConfig(**raw["logging"])

    return cfg
