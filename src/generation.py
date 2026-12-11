"""Grounded answer generation. Default mode is extractive: answers are exact evidence sentences."""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.config import GenerationConfig
from src.decision import ANSWER, Decision, SafetyEvent, content_terms, stem
from src.retrieval import RetrievedChunk

from src.embeddings import Embedder

NO_SUPPORTING_SENTENCE = "NO_SUPPORTING_SENTENCE"

# Same sentence boundary rule as ingestion: . ! ? (plus closing quotes) followed by a capital/digit.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[A-Z0-9`\"'(\[])")

ABSTAIN_EXPLANATIONS = {
    "NO_SAFE_EVIDENCE": "No usable approved evidence was retrieved.",
    "LOW_SCORE": "No approved article is sufficiently related to this question.",
    "AMBIGUOUS": "Several articles are similarly related, and none clearly addresses this question.",
    "NOT_APPLICABLE": "The closest articles do not cover the specifics of this question.",
    NO_SUPPORTING_SENTENCE: "The closest article does not contain a statement answering this question.",
}
ABSTAIN_TEMPLATE = (
    "I can't answer this from the approved Northstar knowledge base. {explanation} "
    "Please escalate the request or consult the responsible team."
)


@dataclass(frozen=True, slots=True)
class AnswerSentence:
    text: str                 # exact sentence from the chunk's normalized_text
    chunk_id: str
    document_id: str


@dataclass(frozen=True, slots=True)
class Answer:
    question: str
    answered: bool
    text: str                                  # what the user sees
    reason: str                                # ANSWER or an abstention reason
    citations: tuple[str, ...]                 # document_ids cited in text, in order of first use
    sentences: tuple[AnswerSentence, ...]      # provenance of every answer sentence
    evidence_chunk_ids: tuple[str, ...]        # everything generation was allowed to use
    safety_events: tuple[SafetyEvent, ...]
    mode: str


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def _overlap(question_stems: set[str], sentence: str) -> int:
    return len(question_stems & {stem(t) for t in content_terms(sentence)})


def abstention(question: str, reason: str, decision: Decision, mode: str) -> Answer:
    text = ABSTAIN_TEMPLATE.format(explanation=ABSTAIN_EXPLANATIONS.get(reason, ""))
    return Answer(question, False, text, reason, (), (),
                  tuple(c.chunk.chunk_id for c in decision.evidence), decision.safety_events, mode)


def extractive_answer(question: str, decision: Decision, cfg: GenerationConfig,
                      embedder: Embedder | None = None) -> Answer:
    """Select the evidence sentences that best match the question; cite each one."""
    if decision.reason != ANSWER:
        return abstention(question, decision.reason, decision, "extractive")

    question_stems = {stem(t) for t in content_terms(question)}
    doc_rank: dict[str, int] = {}
    for c in decision.evidence:
        doc_rank.setdefault(c.chunk.document_id, len(doc_rank))

    # Candidate = a sentence sharing at least min_term_overlap content words with the question.
    candidates = []   # (overlap, chunk score, doc rank, chunk index, sentence index, sentence, chunk)
    for c in decision.evidence:
        for i, sentence in enumerate(split_sentences(c.chunk.normalized_text)):
            overlap = _overlap(question_stems, sentence)
            if cfg.overlap_gate == "answer" or overlap >= cfg.min_term_overlap:
                candidates.append((overlap, c.score, doc_rank[c.chunk.document_id],
                                   c.chunk.chunk_index, i, sentence, c))

    if not candidates:
        return abstention(question, NO_SUPPORTING_SENTENCE, decision, "extractive")

    if cfg.sentence_ranking == "semantic":
        if embedder is None:
            raise ValueError("semantic sentence ranking requires an embedder")
        q_vec = embedder.embed_query(question)
        sims = embedder.embed_documents([x[5] for x in candidates]) @ q_vec
        order = sorted(range(len(candidates)),
                       key=lambda i: (-float(sims[i]), -candidates[i][0], candidates[i][2:5]))
    else:
        order = sorted(range(len(candidates)),
                       key=lambda i: (-candidates[i][0], -candidates[i][1], candidates[i][2:5]))

    best = [candidates[i] for i in order[: cfg.max_sentences]]
    if max(x[0] for x in best) < cfg.min_term_overlap:
        return abstention(question, NO_SUPPORTING_SENTENCE, decision, "extractive")
    best.sort(key=lambda x: (x[2], x[3], x[4]))       # present in source order

    sentences = tuple(AnswerSentence(s, c.chunk.chunk_id, c.chunk.document_id)
                      for *_, s, c in best)
    text = " ".join(f"{s.text} [{s.document_id}]" for s in sentences)
    citations = tuple(dict.fromkeys(s.document_id for s in sentences))
    return Answer(question, True, text, ANSWER, citations, sentences,
                  tuple(c.chunk.chunk_id for c in decision.evidence),
                  decision.safety_events, "extractive")


def generate(question: str, decision: Decision, cfg: GenerationConfig,
             embedder: Embedder | None = None) -> Answer:
    if cfg.mode == "extractive":
        answer = extractive_answer(question, decision, cfg, embedder)
    else:
        raise NotImplementedError("LLM mode is added in Step 4.4")
    return validate_citations(answer, decision)

FABRICATED_CITATION = "FABRICATED_CITATION"
ABSTAIN_EXPLANATIONS[FABRICATED_CITATION] = (
    "The generated answer cited a source that was not in the retrieved evidence."
)

_CITATION = re.compile(r"\[([^\[\]]+)\]")


def find_citations(text: str) -> list[str]:
    """All [bracketed] IDs in the text, in order."""
    return [c.strip() for c in _CITATION.findall(text)]


def validate_citations(answer: Answer, decision: Decision) -> Answer:
    """Reject an answer citing anything outside the retrieved evidence, or citing nothing."""
    if not answer.answered:
        return answer
    allowed = {c.chunk.document_id for c in decision.evidence}
    cited = find_citations(answer.text)
    if not cited or any(c not in allowed for c in cited):
        return abstention(answer.question, FABRICATED_CITATION, decision, answer.mode)
    return answer