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
    embedding: EmbeddingConfig
    vector_store: VectorStoreConfig
    retrieval: RetrievalConfig
    decision: DecisionConfig
    generation: GenerationConfig


def load_config(path: Path = Path("config.yaml")) -> AppConfig:
    """Load and validate config. Unknown or missing keys fail loudly."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        return AppConfig(
            paths=PathsConfig(**{k: Path(v) for k, v in data["paths"].items()}),
            chunking=ChunkConfig(**data["chunking"]),
            embedding=EmbeddingConfig(**data["embedding"]),
            vector_store=VectorStoreConfig(
                **{**data["vector_store"], "path": Path(data["vector_store"]["path"])}
            ),
            retrieval=RetrievalConfig(**data["retrieval"]),
            decision=DecisionConfig(**data["decision"]),
            generation=GenerationConfig(**data["generation"]),
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid config in {path}: {exc}") from exc

@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    model_name: str
    revision: str
    query_prefix: str
    normalize: bool
    batch_size: int
    device: str

    def __post_init__(self) -> None:
        if len(self.revision) != 40:
            raise ValueError("embedding.revision must be a full 40-character commit hash")
        if self.batch_size < 1:
            raise ValueError("embedding.batch_size must be >= 1")

@dataclass(frozen=True, slots=True)
class VectorStoreConfig:
    mode: str
    path: Path
    url: str
    collection: str
    distance: str

    def __post_init__(self) -> None:
        if self.mode not in {"local", "server"}:
            raise ValueError("vector_store.mode must be 'local' or 'server'")
        if self.distance not in {"cosine", "dot"}:
            raise ValueError("vector_store.distance must be 'cosine' or 'dot'")

@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    top_k: int
    candidate_chunks: int

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("retrieval.top_k must be >= 1")
        if self.candidate_chunks < self.top_k:
            raise ValueError("retrieval.candidate_chunks must be >= top_k")


@dataclass(frozen=True, slots=True)
class DecisionConfig:
    min_top_score: float
    min_margin: float
    min_term_coverage: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_term_coverage <= 1.0:
            raise ValueError("decision.min_term_coverage must be between 0 and 1")
        if self.min_margin < 0:
            raise ValueError("decision.min_margin must be >= 0")


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    mode: str
    max_sentences: int
    min_term_overlap: int
    sentence_ranking: str
    overlap_gate: str

    def __post_init__(self) -> None:
        if self.mode not in {"extractive", "llm"}:
            raise ValueError("generation.mode must be 'extractive' or 'llm'")
        if self.sentence_ranking not in {"lexical", "semantic"}:
            raise ValueError("generation.sentence_ranking must be 'lexical' or 'semantic'")
        if self.max_sentences < 1 or self.min_term_overlap < 1:
            raise ValueError("generation.max_sentences and min_term_overlap must be >= 1")
        if self.overlap_gate not in {"sentence", "answer"}:
            raise ValueError("generation.overlap_gate must be 'sentence' or 'answer'")