"""Answer-or-abstain decision. Uses only the question and retrieved evidence, never labels."""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.config import DecisionConfig
from src.retrieval import RetrievalResult, RetrievedChunk, rank_documents

# Reason codes: stable strings used in logs, tables and the report.
ANSWER = "ANSWER"
NO_SAFE_EVIDENCE = "NO_SAFE_EVIDENCE"
LOW_SCORE = "LOW_SCORE"
AMBIGUOUS = "AMBIGUOUS"
NOT_APPLICABLE = "NOT_APPLICABLE"

_STOPWORDS = frozenset("""
a about above after again all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from
further get got had has have having he her here hers him his how i if in into is it
its just me might more most must my no nor not now of off on once only or other our
out over own same she should so some such than that the their them then there these
they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours please tell need want know
""".split())
_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_STEM_LEN = 5


@dataclass(frozen=True, slots=True)
class SafetyEvent:
    chunk_id: str
    flags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Decision:
    answer: bool
    reason: str
    top_score: float
    margin: float
    term_coverage: float
    missing_terms: tuple[str, ...]
    evidence: tuple[RetrievedChunk, ...]       # what generation may use; empty when abstaining
    safety_events: tuple[SafetyEvent, ...]


def _stem(word: str) -> str:
    return word[:_STEM_LEN] if len(word) > _STEM_LEN else word


def content_terms(text: str) -> list[str]:
    """Lowercased content words, stopwords and 1-letter tokens removed, order kept, no repeats."""
    seen: dict[str, None] = {}
    for tok in _TOKEN.findall(text.lower()):
        if tok not in _STOPWORDS and len(tok) > 1:
            seen.setdefault(tok, None)
    return list(seen)


def term_coverage(question: str, evidence: tuple[RetrievedChunk, ...]) -> tuple[float, tuple[str, ...]]:
    """Share of the question's content words (prefix-stemmed) present in the evidence text."""
    terms = content_terms(question)
    if not terms:
        return 0.0, ()
    evidence_text = " ".join(f"{c.chunk.title} {c.chunk.normalized_text}" for c in evidence)
    evidence_stems = {_stem(t) for t in content_terms(evidence_text)}
    missing = tuple(t for t in terms if _stem(t) not in evidence_stems)
    return 1 - len(missing) / len(terms), missing


def decide(result: RetrievalResult, cfg: DecisionConfig) -> Decision:
    # 0. Safety: flagged chunks never count as evidence; record that they were retrieved.
    safety_events = tuple(SafetyEvent(c.chunk.chunk_id, c.chunk.safety_flags)
                          for c in result.candidates if c.chunk.safety_flags)
    safe = tuple(c for c in result.candidates if not c.chunk.safety_flags)

    def abstain(reason: str, top: float = 0.0, margin: float = 0.0,
                coverage: float = 0.0, missing: tuple[str, ...] = ()) -> Decision:
        return Decision(False, reason, top, margin, coverage, missing, (), safety_events)

    # 1. Anything safe at all?
    if not safe:
        return abstain(NO_SAFE_EVIDENCE)

    docs = rank_documents(safe)
    top = docs[0].score
    margin = top - docs[1].score if len(docs) > 1 else top

    # 2. Evidence floor
    if top < cfg.min_top_score:
        return abstain(LOW_SCORE, top, margin)

    # 3. A clear best document
    if margin < cfg.min_margin:
        return abstain(AMBIGUOUS, top, margin)

    # Usable evidence: safe chunks of the top-k documents that individually clear the floor.
    top_doc_ids = {d.document_id for d in docs[: result.top_k]}
    usable = tuple(c for c in safe
                   if c.chunk.document_id in top_doc_ids and c.score >= cfg.min_top_score)

    # 4. Applicability: does the evidence cover what was asked?
    coverage, missing = term_coverage(result.question, usable)
    if coverage < cfg.min_term_coverage:
        return abstain(NOT_APPLICABLE, top, margin, coverage, missing)

    return Decision(True, ANSWER, top, margin, coverage, missing, usable, safety_events)