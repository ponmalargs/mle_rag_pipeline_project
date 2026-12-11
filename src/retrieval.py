"""Retrieval: question -> ranked chunks and documents, from a verified-current index."""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from src.config import AppConfig, load_config
from src.embeddings import Embedder
from src.indexing import StaleIndexError, ensure_index_current
from src.ingestion import Chunk
from src.vector_store import open_client

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int                      # 1-based rank among candidate chunks


@dataclass(frozen=True, slots=True)
class RankedDocument:
    document_id: str
    score: float                   # score of the document's best chunk
    best_chunk_id: str
    rank: int                      # 1-based rank among documents


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    question: str
    candidates: tuple[RetrievedChunk, ...]
    documents: tuple[RankedDocument, ...]
    top_k: int

    @property
    def top_documents(self) -> tuple[RankedDocument, ...]:
        return self.documents[: self.top_k]

    @property
    def evidence(self) -> tuple[RetrievedChunk, ...]:
        """Candidate chunks belonging to the top-k documents, best first."""
        keep = {d.document_id for d in self.top_documents}
        return tuple(c for c in self.candidates if c.chunk.document_id in keep)

    @property
    def flagged_evidence(self) -> tuple[RetrievedChunk, ...]:
        return tuple(c for c in self.evidence if c.chunk.safety_flags)

    @property
    def top_score(self) -> float:
        return self.candidates[0].score if self.candidates else 0.0


def rank_documents(candidates: tuple[RetrievedChunk, ...]) -> tuple[RankedDocument, ...]:
    """Document score = its best chunk's score. Candidates must already be sorted best first."""
    seen: dict[str, RetrievedChunk] = {}
    for c in candidates:
        seen.setdefault(c.chunk.document_id, c)
    return tuple(
        RankedDocument(doc_id, best.score, best.chunk.chunk_id, rank)
        for rank, (doc_id, best) in enumerate(seen.items(), start=1)
    )


class Retriever:
    """Holds the model and a Qdrant client. Use as a context manager (local mode locks storage)."""

    def __init__(self, cfg: AppConfig, project_root: Path) -> None:
        ensure_index_current(cfg, project_root)          # refuse to serve from a stale index
        self.cfg = cfg
        self.embedder = Embedder(cfg.embedding)
        self.client = open_client(cfg.vector_store, project_root)

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "Retriever":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def retrieve(self, question: str) -> RetrievalResult:
        question = question.strip()
        if not question:
            raise ValueError("Question is empty")

        vector = self.embedder.embed_query(question)
        hits = self.client.query_points(
            self.cfg.vector_store.collection,
            query=vector.tolist(),
            limit=self.cfg.retrieval.candidate_chunks,
            with_payload=True,
        ).points

        # Sort by score, then chunk_id, so ties are broken identically on every run.
        scored = sorted(((Chunk.from_record(h.payload), float(h.score)) for h in hits),
                        key=lambda pair: (-pair[1], pair[0].chunk_id))
        candidates = tuple(RetrievedChunk(c, s, r) for r, (c, s) in enumerate(scored, start=1))
        return RetrievalResult(question, candidates, rank_documents(candidates),
                               self.cfg.retrieval.top_k)


def print_result(result: RetrievalResult, out=sys.stdout) -> None:
    print(f"Q: {result.question}", file=out)
    print(f"{'rank':>4} {'score':>6}  {'document_id':28} best chunk", file=out)
    for d in result.documents:
        marker = "*" if d.rank <= result.top_k else " "
        print(f"{marker}{d.rank:>3} {d.score:>6.3f}  {d.document_id:28} {d.best_chunk_id}", file=out)
    if result.flagged_evidence:
        print(f"Safety-flagged evidence: {[c.chunk.chunk_id for c in result.flagged_evidence]}",
              file=out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.retrieval",
                                     description="Show retrieval results for questions.")
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--log-level", default="WARNING",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level, stream=sys.stderr,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    config_path = args.config.resolve()
    try:
        with Retriever(load_config(config_path), config_path.parent) as retriever:
            for q in args.questions:
                print_result(retriever.retrieve(q))
                print()
    except StaleIndexError as exc:
        logger.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())