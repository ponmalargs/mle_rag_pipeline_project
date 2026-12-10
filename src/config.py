"""Application configuration. config.yaml is the single source of truth."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True, slots=True)
class ChunkConfig:
    max_chars: int
    min_chars: int
    sentence_overlap: int

    def __post_init__(self) -> None:
        if not 0 < self.min_chars < self.max_chars:
            raise ValueError("Require 0 < min_chars < max_chars")
        if self.sentence_overlap < 0:
            raise ValueError("sentence_overlap must be >= 0")


@dataclass(frozen=True, slots=True)
class PathsConfig:
    knowledge_base: Path
    artifacts: Path
    calibration_set: Path
    final_set: Path


@dataclass(frozen=True, slots=True)
class AppConfig:
    paths: PathsConfig
    chunking: ChunkConfig


def load_config(path: Path = Path("config.yaml")) -> AppConfig:
    """Load and validate config. Unknown or missing keys fail loudly."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        return AppConfig(
            paths=PathsConfig(**{k: Path(v) for k, v in data["paths"].items()}),
            chunking=ChunkConfig(**data["chunking"]),
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid config in {path}: {exc}") from exc