"""Local embedding model wrapper. The rest of the system depends on this, not on the library."""
from __future__ import annotations

import logging

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EmbeddingConfig

logger = logging.getLogger(__name__)


class Embedder:
    def __init__(self, cfg: EmbeddingConfig) -> None:
        self.cfg = cfg
        logger.info("Loading %s @ %s on %s", cfg.model_name, cfg.revision[:12], cfg.device)
        self._model = SentenceTransformer(cfg.model_name, revision=cfg.revision, device=cfg.device)

    @property
    def dimension(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed chunk texts (no prefix). Returns float32 array of shape (n, dimension)."""
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        """Embed one user question, with the model's query prefix. Shape (dimension,)."""
        return self._encode([self.cfg.query_prefix + text])[0]

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            normalize_embeddings=self.cfg.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)