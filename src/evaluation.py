"""Evaluation data and metrics, shared by calibration (Step 3) and final evaluation (Step 5)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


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