"""Evaluation data and metrics, shared by calibration (Step 3) and final evaluation (Step 5)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import argparse
import dataclasses
import hashlib
import logging
import statistics
import sys
from datetime import datetime, timezone

from src.config import AppConfig, load_config
from src.generation import find_citations
from src.indexing import StaleIndexError, read_index_manifest
from src.utils import atomic_write_text, git_state

logger = logging.getLogger(__name__)
K = 3   # documents; must match retrieval.top_k (checked at run time)


@dataclass(frozen=True, slots=True)
class EvalCase:
    id: str
    question: str
    expected_sources: tuple[str, ...]
    required_terms: tuple[str, ...]     # answer key for scoring only: never used by the pipeline
    should_abstain: bool


def load_cases(path: Path) -> list[EvalCase]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalCase(
            id=c["id"],
            question=c["question"],
            expected_sources=tuple(c["expected_sources"]),
            required_terms=tuple(c["required_terms"]),
            should_abstain=c["should_abstain"],
        )
        for c in data
    ]


def recall_at_k(expected: tuple[str, ...], ranked_doc_ids: list[str], k: int) -> float | None:
    """Fraction of expected documents in the top-k ranked documents. None if nothing expected."""
    if not expected:
        return None
    return len(set(expected) & set(ranked_doc_ids[:k])) / len(set(expected))


def reciprocal_rank(expected: tuple[str, ...], ranked_doc_ids: list[str]) -> float | None:
    """1 / rank of the first expected document; 0.0 if not retrieved. None if nothing expected."""
    if not expected:
        return None
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in expected:
            return 1.0 / rank
    return 0.0


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def answer_relevance(case: EvalCase, answer_text: str, answered: bool) -> tuple[float | None, list[str]]:
    """Share of required terms present in the answer. Abstaining on a supported case scores 0."""
    if case.should_abstain:
        return None, []
    if not answered:
        return 0.0, list(case.required_terms)
    text = _norm(answer_text)
    missing = [t for t in case.required_terms if _norm(t) not in text]
    total = len(case.required_terms)
    return (1.0 if total == 0 else 1 - len(missing) / total), missing


def faithfulness(response) -> float | None:
    """Literal support: each sentence verbatim in its attributed evidence chunk; citations valid."""
    a = response.answer
    if not a.answered or not a.sentences:
        return None
    if a.mode != "extractive":
        return None                                   # paraphrases: unrated without a validated judge
    chunks = {c.chunk.chunk_id: c.chunk for c in response.retrieval.candidates}
    evidence = set(a.evidence_chunk_ids)
    allowed_docs = {chunks[cid].document_id for cid in evidence if cid in chunks}
    cited = find_citations(a.text)
    if not cited or any(c not in allowed_docs for c in cited):
        return 0.0
    supported = sum(
        1 for s in a.sentences
        if s.chunk_id in evidence and s.chunk_id in chunks
        and chunks[s.chunk_id].document_id == s.document_id
        and _norm(s.text) in _norm(chunks[s.chunk_id].normalized_text)
    )
    return supported / len(a.sentences)


def citation_precision(case: EvalCase, response) -> float | None:
    a = response.answer
    if case.should_abstain or not a.answered or not a.citations:
        return None
    return sum(c in case.expected_sources for c in a.citations) / len(a.citations)


def evaluate_case(case: EvalCase, response) -> dict:
    ranked = [d.document_id for d in response.retrieval.documents]
    a, d = response.answer, response.decision
    relevance, missing = answer_relevance(case, a.text, a.answered)
    return {
        "id": case.id,
        "question": case.question,
        "should_abstain": case.should_abstain,
        "answered": a.answered,
        "decision_correct": a.answered != case.should_abstain,
        "reason": a.reason,
        "expected_sources": list(case.expected_sources),
        "top_documents": ranked[:K],
        "rr": reciprocal_rank(case.expected_sources, ranked),
        "recall_at_k": recall_at_k(case.expected_sources, ranked, K),
        "answer_relevance": relevance,
        "missing_terms": missing,
        "faithfulness": faithfulness(response),
        "citation_precision": citation_precision(case, response),
        "citations": list(a.citations),
        "answer": a.text,
        "answer_chunks": [s.chunk_id for s in a.sentences],
        "scores": {"top": round(d.top_score, 4), "margin": round(d.margin, 4),
                   "coverage": round(d.term_coverage, 3)},
        "safety_events": [e.chunk_id for e in a.safety_events],
    }


def _mean(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(statistics.mean(vals), 3) if vals else None


def summarize(rows: list[dict]) -> dict:
    supported = [r for r in rows if not r["should_abstain"]]
    unsupported = [r for r in rows if r["should_abstain"]]
    return {
        "cases": len(rows),
        "supported": len(supported),
        "unsupported": len(unsupported),
        f"recall@{K}": _mean([r["recall_at_k"] for r in supported]),
        "mrr": _mean([r["rr"] for r in supported]),
        "decision_accuracy": round(sum(r["decision_correct"] for r in rows) / len(rows), 3),
        "correct_answers": sum(r["answered"] for r in supported),
        "false_abstentions": sum(not r["answered"] for r in supported),
        "correct_abstentions": sum(not r["answered"] for r in unsupported),
        "false_answers": sum(r["answered"] for r in unsupported),
        "answer_relevance": _mean([r["answer_relevance"] for r in supported]),
        "answer_relevance_answered_only": _mean(
            [r["answer_relevance"] for r in supported if r["answered"]]),
        "faithfulness": _mean([r["faithfulness"] for r in rows]),
        "citation_precision": _mean([r["citation_precision"] for r in rows]),
        "cases_with_safety_events": sum(bool(r["safety_events"]) for r in rows),
    }


def run_metadata(cfg: AppConfig, root: Path, set_name: str, set_path: Path, allow_dirty: bool) -> dict:
    index = read_index_manifest(root / cfg.paths.artifacts)
    return {
        "set": set_name,
        "set_file": str(set_path.relative_to(root).as_posix()),
        "set_sha256": hashlib.sha256(set_path.read_bytes()).hexdigest(),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "allow_dirty": allow_dirty,
        "generation_mode": cfg.generation.mode,
        "embedding": {k: index["embedding"][k] for k in ("model_name", "revision")},
        "index_built_from_chunks_sha256": index["source"]["chunks_sha256"],
        "config": dataclasses.asdict(cfg),
    }


def _fmt(v, digits: int = 2) -> str:
    return "–" if v is None else f"{v:.{digits}f}"


def results_markdown(rows: list[dict], summary: dict, meta: dict) -> str:
    s = summary
    lines = [
        f"# Evaluation results: {meta['set']}",
        "",
        f"- Set: `{meta['set_file']}` (sha256 `{meta['set_sha256'][:16]}…`), {s['cases']} cases "
        f"({s['supported']} supported, {s['unsupported']} unsupported)",
        f"- Code: commit `{meta['git']['commit']}` (uncommitted changes: {meta['git']['dirty']})",
        f"- Generation mode: {meta['generation_mode']}; embedding "
        f"`{meta['embedding']['model_name']}` @ `{meta['embedding']['revision'][:12]}`",
        f"- Run at: {meta['created_at']}",
        "",
        "## Metrics",
        "",
        "| Metric | Value |", "|---|---|",
        f"| recall@{K} | {_fmt(s[f'recall@{K}'], 3)} |",
        f"| MRR | {_fmt(s['mrr'], 3)} |",
        f"| Decision accuracy | {_fmt(s['decision_accuracy'], 3)} |",
        f"| Answer relevance (all supported) | {_fmt(s['answer_relevance'], 3)} |",
        f"| Answer relevance (answered supported only) | {_fmt(s['answer_relevance_answered_only'], 3)} |",
        f"| Faithfulness (answered) | {_fmt(s['faithfulness'], 3)} |",
        f"| Citation precision (answered supported) | {_fmt(s['citation_precision'], 3)} |",
        f"| Cases with safety events | {s['cases_with_safety_events']} |",
        "",
        "## Decisions",
        "",
        "| | Should answer | Should abstain |", "|---|---:|---:|",
        f"| **Answered** | {s['correct_answers']} | {s['false_answers']} (false answers) |",
        f"| **Abstained** | {s['false_abstentions']} (false abstentions) | {s['correct_abstentions']} |",
        "",
        "## Per-question results",
        "",
        "| id | expected | decision | ok | top-3 documents | RR | relevance | missing terms | faithful | cited | safety |",
        "|---|---|---|---|---|---:|---:|---|---:|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['id']} | {', '.join(r['expected_sources']) or '(abstain)'} | {r['reason']} | "
            f"{'✓' if r['decision_correct'] else '✗'} | {', '.join(r['top_documents'])} | "
            f"{_fmt(r['rr'])} | {_fmt(r['answer_relevance'])} | {', '.join(r['missing_terms']) or ''} | "
            f"{_fmt(r['faithfulness'])} | {', '.join(r['citations'])} | "
            f"{', '.join(r['safety_events'])} |"
        )
    lines += ["", "## Answers", ""]
    for r in rows:
        lines += [f"**{r['id']}**: {r['question']}", "", f"> {r['answer']}", ""]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from src.assistant import Assistant    # imported here to keep module imports light

    parser = argparse.ArgumentParser(prog="python -m src.evaluation",
                                     description="Evaluate the end-to-end assistant on a labelled set.")
    parser.add_argument("--set", choices=["calibration", "final"], required=True)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--allow-dirty", action="store_true",
                        help="permit a final run with uncommitted changes (recorded in results)")
    parser.add_argument("--force", action="store_true",
                        help="overwrite existing final results (must be explained in the report)")
    args = parser.parse_args(argv)
    logging.basicConfig(level="WARNING", stream=sys.stderr,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    config_path = args.config.resolve()
    root = config_path.parent
    cfg = load_config(config_path)
    set_path = root / (cfg.paths.calibration_set if args.set == "calibration" else cfg.paths.final_set)
    out_json = root / "reports" / f"evaluation_results_{args.set}.json"
    out_md = root / "reports" / f"evaluation_results_{args.set}.md"

    if cfg.retrieval.top_k != K:
        logger.error("retrieval.top_k (%d) differs from evaluation K (%d)", cfg.retrieval.top_k, K)
        return 2
    if args.set == "final":
        if git_state()["dirty"] and not args.allow_dirty:
            logger.error("Uncommitted changes: commit (and tag eval-freeze) before the final run")
            return 2
        if out_json.exists() and not args.force:
            logger.error("%s exists. The final set is run once; use --force only for a documented "
                         "re-run (e.g. a bug fix) and explain it in the report", out_json)
            return 2

    cases = load_cases(set_path)
    try:
        with Assistant(cfg, root) as assistant:
            rows = [evaluate_case(c, assistant.ask(c.question)) for c in cases]
    except StaleIndexError as exc:
        logger.error("%s", exc)
        return 2

    summary = summarize(rows)
    meta = run_metadata(cfg, root, args.set, set_path, args.allow_dirty)
    atomic_write_text(out_json, json.dumps({"meta": meta, "summary": summary, "rows": rows},
                                           indent=2, ensure_ascii=False, default=str) + "\n")
    report = results_markdown(rows, summary, meta)
    atomic_write_text(out_md, report)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())