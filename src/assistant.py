"""End-to-end assistant: the single pipeline used by the CLI and by evaluation."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from src.config import AppConfig, load_config
from src.decision import Decision, decide
from src.generation import Answer, generate
from src.indexing import StaleIndexError
from src.retrieval import RetrievalResult, Retriever

logger = logging.getLogger(__name__)
safety_logger = logging.getLogger("src.assistant.safety")


@dataclass(frozen=True, slots=True)
class Response:
    retrieval: RetrievalResult
    decision: Decision
    answer: Answer

    def to_dict(self) -> dict:
        a, d, r = self.answer, self.decision, self.retrieval
        return {
            "question": a.question,
            "answered": a.answered,
            "reason": a.reason,
            "answer": a.text,
            "citations": list(a.citations),
            "answer_sentences": [
                {"chunk_id": s.chunk_id, "document_id": s.document_id, "text": s.text}
                for s in a.sentences
            ],
            "evidence_chunk_ids": list(a.evidence_chunk_ids),
            "scores": {"top": round(d.top_score, 4), "margin": round(d.margin, 4),
                       "term_coverage": round(d.term_coverage, 3)},
            "top_documents": [{"document_id": doc.document_id, "score": round(doc.score, 4)}
                              for doc in r.top_documents],
            "safety_events": [{"chunk_id": e.chunk_id, "flags": list(e.flags)}
                              for e in a.safety_events],
            "generation_mode": a.mode,
        }


class Assistant:
    """Question in, Response out. Use as a context manager (local Qdrant locks its storage)."""

    def __init__(self, cfg: AppConfig, project_root: Path) -> None:
        self.cfg = cfg
        self.retriever = Retriever(cfg, project_root)

    def close(self) -> None:
        self.retriever.close()

    def __enter__(self) -> "Assistant":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def ask(self, question: str) -> Response:
        retrieval = self.retriever.retrieve(question)
        decision = decide(retrieval, self.cfg.decision)
        answer = generate(retrieval.question, decision, self.cfg.generation,
                          self.retriever.embedder)
        for event in answer.safety_events:
            # IDs and pattern names only: never the flagged text itself.
            safety_logger.warning("Safety event: flagged chunk %s retrieved (%s); excluded from answer",
                                  event.chunk_id, ", ".join(event.flags))
        return Response(retrieval, decision, answer)


def print_response(resp: Response, out=sys.stdout) -> None:
    a, d = resp.answer, resp.decision
    print(f"Q: {a.question}", file=out)
    print(f"A: {a.text}", file=out)
    status = "answered" if a.answered else "abstained"
    print(f"   [{status}: {a.reason} | top {d.top_score:.3f}, margin {d.margin:.3f}, "
          f"coverage {d.term_coverage:.2f}]", file=out)
    if a.sentences:
        print(f"   sources: {', '.join(dict.fromkeys(s.chunk_id for s in a.sentences))}", file=out)
    if a.safety_events:
        print(f"   safety events: {', '.join(e.chunk_id for e in a.safety_events)}", file=out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m src.assistant",
        description="Ask the Northstar support assistant. Without questions: interactive mode.")
    parser.add_argument("questions", nargs="*")
    parser.add_argument("--json", action="store_true", help="print full responses as JSON")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--log-level", default="WARNING",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level, stream=sys.stderr,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    config_path = args.config.resolve()
    try:
        with Assistant(load_config(config_path), config_path.parent) as assistant:
            def handle(q: str) -> None:
                try:
                    resp = assistant.ask(q)
                except ValueError as exc:          # e.g. empty question
                    print(f"Error: {exc}", file=sys.stderr)
                    return
                if args.json:
                    print(json.dumps(resp.to_dict(), indent=2, ensure_ascii=False))
                else:
                    print_response(resp)
                    print()

            if args.questions:
                for q in args.questions:
                    handle(q)
            else:
                print("Northstar support assistant. Empty line or Ctrl+D to quit.")
                while True:
                    try:
                        q = input("> ").strip()
                    except EOFError:
                        break
                    if not q:
                        break
                    handle(q)
    except StaleIndexError as exc:
        logger.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())