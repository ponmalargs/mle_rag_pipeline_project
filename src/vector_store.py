"""Qdrant access: client creation and collection setup. Other modules use these functions,
not qdrant_client directly, so the backend stays replaceable."""
from __future__ import annotations

import logging
import os
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

from src.config import VectorStoreConfig

logger = logging.getLogger(__name__)

_DISTANCES = {"cosine": Distance.COSINE, "dot": Distance.DOT}

# Payload fields used for filtering at query time.
PAYLOAD_INDEXES = {
    "document_id": PayloadSchemaType.KEYWORD,
    "safety_flags": PayloadSchemaType.KEYWORD,   # keyword index also works on lists of strings
}


def open_client(cfg: VectorStoreConfig, project_root: Path) -> QdrantClient:
    """Create a Qdrant client for local (embedded) or server mode."""
    if cfg.mode == "local":
        path = project_root / cfg.path
        path.mkdir(parents=True, exist_ok=True)
        logger.info("Qdrant local mode at %s", path)
        return QdrantClient(path=str(path))
    logger.info("Qdrant server mode at %s", cfg.url)
    return QdrantClient(url=cfg.url, api_key=os.getenv("QDRANT_API_KEY"))


def recreate_collection(client: QdrantClient, cfg: VectorStoreConfig, dimension: int) -> None:
    """Delete the collection if it exists and create it empty with the given vector size."""
    if client.collection_exists(cfg.collection):
        logger.info("Deleting existing collection '%s'", cfg.collection)
        client.delete_collection(cfg.collection)

    client.create_collection(
        collection_name=cfg.collection,
        vectors_config=VectorParams(size=dimension, distance=_DISTANCES[cfg.distance]),
    )
    for field_name, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(cfg.collection, field_name=field_name, field_schema=schema)
    logger.info("Created collection '%s' (dim=%d, distance=%s)", cfg.collection, dimension, cfg.distance)


def describe_collection(client: QdrantClient, cfg: VectorStoreConfig) -> dict:
    """Key facts about the collection, for checks and the index manifest."""
    info = client.get_collection(cfg.collection)
    vectors = info.config.params.vectors
    return {
        "collection": cfg.collection,
        "points_count": client.count(cfg.collection, exact=True).count,
        "vector_size": vectors.size,
        "distance": str(vectors.distance.value).lower(),
    }