"""Indexing stage: chunks.jsonl -> embeddings -> Qdrant points."""
from __future__ import annotations

import logging
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from src.config import VectorStoreConfig
from src.embeddings import Embedder
from src.ingestion import Chunk

from src.vector_store import describe_collection, PAYLOAD_INDEXES

import argparse
import sys
from contextlib import closing

from src.config import load_config
from src.ingestion import read_chunks
from src.vector_store import open_client, recreate_collection

SELF_MATCH_MIN_SCORE = 0.999   # a chunk's own vector must score ~1.0 against itself

logger = logging.getLogger(__name__)

# Fixed namespace so chunk IDs map to the same point UUIDs on every machine and run.
POINT_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "northstar-rag.chunks")
UPSERT_BATCH_SIZE = 64


def point_id(chunk_id: str) -> str:
    """Deterministic Qdrant point ID for a chunk ID like 'billing-refunds#0'."""
    return str(uuid.uuid5(POINT_ID_NAMESPACE, chunk_id))


def build_points(chunks: list[Chunk], embedder: Embedder) -> list[PointStruct]:
    """Embed chunk embedding_text and pair each vector with its chunk record as payload."""
    vectors = embedder.embed_documents([c.embedding_text for c in chunks])
    if len(vectors) != len(chunks):
        raise RuntimeError(f"Got {len(vectors)} vectors for {len(chunks)} chunks")

    return [
        PointStruct(id=point_id(c.chunk_id), vector=v.tolist(), payload=c.to_record())
        for c, v in zip(chunks, vectors)
    ]


def upsert_points(client: QdrantClient, cfg: VectorStoreConfig, points: list[PointStruct]) -> None:
    for start in range(0, len(points), UPSERT_BATCH_SIZE):
        batch = points[start:start + UPSERT_BATCH_SIZE]
        client.upsert(collection_name=cfg.collection, points=batch, wait=True)
        logger.info("Upserted %d/%d points", start + len(batch), len(points))


def index_chunks(client: QdrantClient, cfg: VectorStoreConfig,
                 embedder: Embedder, chunks: list[Chunk]) -> int:
    """Embed and store all chunks. Returns the number of points in the collection."""
    upsert_points(client, cfg, build_points(chunks, embedder))
    count = client.count(cfg.collection, exact=True).count
    if count != len(chunks):
        raise RuntimeError(f"Collection has {count} points, expected {len(chunks)}")
    return count

class IndexVerificationError(Exception):
    """The Qdrant collection does not faithfully represent the chunks it was built from."""


def verify_index(client: QdrantClient, cfg: VectorStoreConfig,
                 embedder: Embedder, chunks: list[Chunk]) -> dict:
    """Check shape, completeness, payload integrity and vector-payload alignment."""
    problems: list[str] = []
    info = describe_collection(client, cfg)

    # 1. Shape
    if info["vector_size"] != embedder.dimension:
        problems.append(f"vector_size {info['vector_size']} != model dimension {embedder.dimension}")
    if info["distance"] != cfg.distance:
        problems.append(f"distance {info['distance']} != configured {cfg.distance}")

    # 2. Completeness
    if info["points_count"] != len(chunks):
        problems.append(f"{info['points_count']} points for {len(chunks)} chunks")

    # 3. Payload integrity
    stored = client.retrieve(cfg.collection, ids=[point_id(c.chunk_id) for c in chunks],
                             with_payload=True, with_vectors=False)
    payload_by_id = {str(p.id): p.payload for p in stored}
    for c in chunks:
        payload = payload_by_id.get(point_id(c.chunk_id))
        if payload is None:
            problems.append(f"{c.chunk_id}: point missing")
        elif payload != c.to_record():
            problems.append(f"{c.chunk_id}: stored payload differs from chunk record")

    # 4. Vector-payload alignment: each chunk must retrieve itself first
    vectors = embedder.embed_documents([c.embedding_text for c in chunks])
    min_self_score = 1.0
    for c, v in zip(chunks, vectors):
        hits = client.query_points(cfg.collection, query=v.tolist(), limit=1,
                                   with_payload=True).points
        if not hits or hits[0].payload["chunk_id"] != c.chunk_id:
            got = hits[0].payload["chunk_id"] if hits else None
            problems.append(f"{c.chunk_id}: self-retrieval returned {got}")
            continue
        min_self_score = min(min_self_score, hits[0].score)
        if hits[0].score < SELF_MATCH_MIN_SCORE:
            problems.append(f"{c.chunk_id}: self-match score {hits[0].score:.4f} too low")

    if problems:
        raise IndexVerificationError(
            f"{len(problems)} index problem(s):\n- " + "\n- ".join(problems)
        )

    summary = {**info, "verified_chunks": len(chunks), "min_self_match_score": round(min_self_score, 6)}
    logger.info("Index verified: %s", summary)
    return summary

import json
import platform
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from src.config import AppConfig, EmbeddingConfig
from src.ingestion import (
    CHUNK_SCHEMA_VERSION, corpus_sha256, discover_sources, load_documents,
    read_manifest, to_document,
)
from src.utils import atomic_write_text, git_state

INDEX_MANIFEST_VERSION = 1
INDEX_MANIFEST_FILE = "index_manifest.json"


class StaleIndexError(Exception):
    """The index no longer matches the current sources, chunks or configuration."""


def _package_versions(*names: str) -> dict[str, str | None]:
    result = {}
    for name in names:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def build_index_manifest(cfg: AppConfig, ingestion_manifest: dict,
                         verification: dict, dimension: int) -> dict:
    vs = cfg.vector_store
    return {
        "manifest_version": INDEX_MANIFEST_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "python": platform.python_version(),
        "packages": _package_versions("sentence-transformers", "torch", "qdrant-client"),
        "embedding": {
            "model_name": cfg.embedding.model_name,
            "revision": cfg.embedding.revision,
            "dimension": dimension,
            "normalize": cfg.embedding.normalize,
            "device": cfg.embedding.device,
            "query_prefix": cfg.embedding.query_prefix,   # recorded; applies at query time only
            "embedded_field": "embedding_text",
        },
        "vector_store": {
            "backend": "qdrant",
            "type": "vector database",
            "mode": vs.mode,
            "location": str(vs.path) if vs.mode == "local" else vs.url,
            "collection": vs.collection,
            "distance": vs.distance,
            "payload_indexes": sorted(PAYLOAD_INDEXES),
            "point_id_scheme": f"uuid5({POINT_ID_NAMESPACE}, chunk_id)",
        },
        "source": {
            "chunk_schema_version": ingestion_manifest["chunk_schema_version"],
            "chunks_sha256": ingestion_manifest["chunks_sha256"],
            "corpus_sha256": ingestion_manifest["corpus_sha256"],
            "chunk_count": ingestion_manifest["chunk_count"],
        },
        "verification": verification,
    }


def write_index_manifest(artifacts_dir: Path, manifest: dict) -> None:
    atomic_write_text(artifacts_dir / INDEX_MANIFEST_FILE,
                      json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def read_index_manifest(artifacts_dir: Path) -> dict:
    path = artifacts_dir / INDEX_MANIFEST_FILE
    if not path.exists():
        raise StaleIndexError(f"{path} not found; run the index rebuild")
    return json.loads(path.read_text(encoding="utf-8"))


def _embedding_fingerprint(e: EmbeddingConfig | dict) -> tuple:
    """Settings that change the stored vectors (query_prefix deliberately excluded)."""
    get = e.get if isinstance(e, dict) else lambda k: getattr(e, k)
    return (get("model_name"), get("revision"), get("normalize"))


def ensure_index_current(cfg: AppConfig, project_root: Path) -> dict:
    """Raise StaleIndexError unless sources, chunks, config and index all agree."""
    artifacts = project_root / cfg.paths.artifacts
    ingestion = read_manifest(artifacts)
    index = read_index_manifest(artifacts)
    problems: list[str] = []

    # Sources vs chunks
    docs = [to_document(r) for r in load_documents(
        discover_sources(project_root / cfg.paths.knowledge_base), project_root)]
    if corpus_sha256(docs) != ingestion["corpus_sha256"]:
        problems.append("source documents changed since ingestion; rebuild ingestion and index")

    # Chunks vs index
    if index["source"]["chunks_sha256"] != ingestion["chunks_sha256"]:
        problems.append("chunks rebuilt since indexing; rebuild the index")
    if index["source"]["chunk_schema_version"] != CHUNK_SCHEMA_VERSION:
        problems.append("chunk schema changed; rebuild ingestion and index")

    # Config vs index
    if _embedding_fingerprint(cfg.embedding) != _embedding_fingerprint(index["embedding"]):
        problems.append("embedding model/revision/normalize changed; rebuild the index")
    vs = index["vector_store"]
    if (vs["collection"], vs["distance"], vs["mode"]) != (
            cfg.vector_store.collection, cfg.vector_store.distance, cfg.vector_store.mode):
        problems.append("vector store settings changed; rebuild the index")

    if problems:
        raise StaleIndexError("Index is not current:\n- " + "\n- ".join(problems))
    return index

def _load_chunks_for_indexing(artifacts: Path) -> list[Chunk]:
    """read_chunks with its errors expressed as 'not current' for the indexing stage."""
    try:
        return read_chunks(artifacts)
    except (FileNotFoundError, ValueError) as exc:
        raise StaleIndexError(f"Chunks unavailable or inconsistent: {exc}") from exc


def run_indexing(cfg: AppConfig, project_root: Path) -> dict:
    """Rebuild the Qdrant collection from chunks.jsonl, verify it, write the index manifest."""
    artifacts = project_root / cfg.paths.artifacts
    (artifacts / INDEX_MANIFEST_FILE).unlink(missing_ok=True)   # invalid until proven valid

    ingestion_manifest = read_manifest(artifacts)
    chunks = _load_chunks_for_indexing(artifacts)
    embedder = Embedder(cfg.embedding)

    with closing(open_client(cfg.vector_store, project_root)) as client:
        recreate_collection(client, cfg.vector_store, dimension=embedder.dimension)
        index_chunks(client, cfg.vector_store, embedder, chunks)
        verification = verify_index(client, cfg.vector_store, embedder, chunks)

    manifest = build_index_manifest(cfg, ingestion_manifest, verification, embedder.dimension)
    write_index_manifest(artifacts, manifest)
    return manifest


def check_indexing(cfg: AppConfig, project_root: Path) -> dict:
    """Confirm the existing index is current and correct, without changing it."""
    index_manifest = ensure_index_current(cfg, project_root)
    chunks = _load_chunks_for_indexing(project_root / cfg.paths.artifacts)
    embedder = Embedder(cfg.embedding)
    with closing(open_client(cfg.vector_store, project_root)) as client:
        verify_index(client, cfg.vector_store, embedder, chunks)
    return index_manifest


def print_index_summary(manifest: dict, out=sys.stdout) -> None:
    e, vs, src, ver = (manifest["embedding"], manifest["vector_store"],
                       manifest["source"], manifest["verification"])
    print(f"Embedding model : {e['model_name']} @ {e['revision'][:12]} (dim {e['dimension']})", file=out)
    print(f"Vector store    : Qdrant {vs['mode']} '{vs['collection']}' ({vs['distance']})", file=out)
    print(f"Points          : {ver['points_count']} (verified {ver['verified_chunks']}, "
          f"min self-match {ver['min_self_match_score']})", file=out)
    print(f"Built from      : chunks_sha256 {src['chunks_sha256'][:16]}… "
          f"corpus_sha256 {src['corpus_sha256'][:16]}…", file=out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.indexing",
                                     description="Embed chunks and build the Qdrant index.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rebuild", action="store_true", help="recreate, index, verify, write manifest")
    mode.add_argument("--check", action="store_true", help="verify the existing index; change nothing")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level, stream=sys.stderr,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    config_path = args.config.resolve()
    try:
        cfg = load_config(config_path)
        run = run_indexing if args.rebuild else check_indexing
        manifest = run(cfg, config_path.parent)
    except (StaleIndexError, IndexVerificationError, FileNotFoundError) as exc:
        logger.error("Indexing failed: %s", exc)
        return 2

    print_index_summary(manifest)
    logger.info("Index %s complete", "rebuild" if args.rebuild else "check")
    return 0


if __name__ == "__main__":
    sys.exit(main())