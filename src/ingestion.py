"""Ingestion pipeline: Markdown sources -> metadata-rich retrieval chunks."""
from __future__ import annotations

import logging
from pathlib import Path

import hashlib
from dataclasses import dataclass

import re
from pathlib import PurePosixPath

import json
from collections import Counter
from dataclasses import field
from src.config import ChunkConfig, AppConfig, load_config

import argparse
import sys
from typing import TextIO


logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".md"}


def discover_sources(kb_dir: Path) -> list[Path]:
    """Return all Markdown files under kb_dir, sorted deterministically.

    Raises if the directory is missing or contains no Markdown sources,
    so we never silently build an empty index.
    """
    if not kb_dir.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")

    sources: list[Path] = []
    for path in kb_dir.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(kb_dir)
        if any(part.startswith(".") for part in rel.parts):
            logger.info("Skipping hidden file: %s", rel)
            continue
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            logger.warning("Skipping non-Markdown file: %s", rel)
            continue
        sources.append(path)

    if not sources:
        raise ValueError(f"No Markdown sources found in {kb_dir}")

    # Sort on the POSIX string so order is identical on macOS, Linux and Windows.
    return sorted(sources, key=lambda p: p.relative_to(kb_dir).as_posix())

@dataclass(frozen=True, slots=True)
class RawDocument:
    """A source file exactly as loaded: decoded and newline-normalised, nothing more."""

    source_path: str   # POSIX path relative to the project root
    text: str          # UTF-8 decoded, BOM removed, newlines normalised to "\n"
    raw_sha256: str    # SHA-256 of the exact bytes on disk (provenance)
    size_bytes: int


def load_document(path: Path, project_root: Path) -> RawDocument:
    """Load one Markdown source with explicit, platform-independent decoding."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path} is not valid UTF-8: {exc}") from exc

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    return RawDocument(
        source_path=path.resolve().relative_to(project_root.resolve()).as_posix(),
        text=text,
        raw_sha256=hashlib.sha256(raw).hexdigest(),
        size_bytes=len(raw),
    )


def load_documents(paths: list[Path], project_root: Path) -> list[RawDocument]:
    """Load all sources, preserving the deterministic order from discover_sources."""
    documents = [load_document(p, project_root) for p in paths]
    logger.info("Loaded %d documents (%d bytes)", len(documents),
                sum(d.size_bytes for d in documents))
    return documents


# ATX level-1 heading: "# Title" or "# Title #". Requires a space after "#".
_H1 = re.compile(r"^#[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_FENCE = re.compile(r"^[ \t]*(```|~~~)")


@dataclass(frozen=True, slots=True)
class Document:
    """A loaded source with its identity resolved."""

    document_id: str     # filename stem; used verbatim in citations, e.g. [billing-refunds]
    title: str
    title_source: str    # "h1" or "filename"
    source_path: str
    text: str
    raw_sha256: str


def extract_title(text: str) -> str | None:
    """Return the first level-1 heading outside fenced code blocks, or None."""
    in_fence = False
    for line in text.split("\n"):
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = _H1.match(line)
        if match:
            return match.group(1).strip()
    return None


def to_document(raw: RawDocument) -> Document:
    """Resolve document_id from the filename and title from the first H1."""
    document_id = PurePosixPath(raw.source_path).stem
    title = extract_title(raw.text)

    if title is None:
        logger.warning("No '# ' title in %s; falling back to filename", raw.source_path)
        return Document(
            document_id=document_id,
            title=document_id.replace("-", " ").replace("_", " ").title(),
            title_source="filename",
            source_path=raw.source_path,
            text=raw.text,
            raw_sha256=raw.raw_sha256,
        )

    return Document(
        document_id=document_id,
        title=title,
        title_source="h1",
        source_path=raw.source_path,
        text=raw.text,
        raw_sha256=raw.raw_sha256,
    )


DOCUMENT_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
EVAL_FIELDS: dict[str, type] = {
    "id": str,
    "question": str,
    "expected_sources": list,
    "required_terms": list,
    "should_abstain": bool,
}


class DataValidationError(Exception):
    """Raised when the corpus or evaluation data is unusable."""


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def raise_if_errors(self) -> None:
        if self.errors:
            raise DataValidationError(
                f"{len(self.errors)} validation error(s):\n- " + "\n- ".join(self.errors)
            )


def validate_documents(documents: list[Document], report: ValidationReport) -> None:
    counts = Counter(d.document_id for d in documents)
    for doc_id, n in counts.items():
        if n > 1:
            paths = [d.source_path for d in documents if d.document_id == doc_id]
            report.errors.append(f"Duplicate document_id '{doc_id}' in {paths}")

    for d in documents:
        if not DOCUMENT_ID_PATTERN.fullmatch(d.document_id):
            report.errors.append(
                f"Invalid document_id '{d.document_id}' ({d.source_path}): "
                "use lowercase letters, digits and single hyphens"
            )
        has_body = any(
            line.strip() and not line.lstrip().startswith("#")
            for line in d.text.split("\n")
        )
        if not has_body:
            report.warnings.append(f"Document '{d.document_id}' has no body text")


def load_eval_set(path: Path, report: ValidationReport) -> list[dict]:
    """Load an evaluation file and check its schema. Never modifies labels."""
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list):
        report.errors.append(f"{path.name}: expected a JSON list of cases")
        return []

    for i, case in enumerate(cases):
        where = f"{path.name}[{i}] ({case.get('id', '?')})"
        for name, expected_type in EVAL_FIELDS.items():
            if name not in case:
                report.errors.append(f"{where}: missing field '{name}'")
            elif not isinstance(case[name], expected_type):
                report.errors.append(
                    f"{where}: '{name}' should be {expected_type.__name__}, "
                    f"got {type(case[name]).__name__}"
                )

    ids = Counter(c.get("id") for c in cases)
    for case_id, n in ids.items():
        if n > 1:
            report.errors.append(f"{path.name}: duplicate case id '{case_id}'")
    return cases


def validate_eval_against_corpus(
    cases: list[dict], set_name: str, document_ids: set[str], report: ValidationReport
) -> None:
    for case in cases:
        sources = case.get("expected_sources", [])
        for source in sources:
            if source not in document_ids:
                report.errors.append(
                    f"{set_name}/{case.get('id')}: expected source '{source}' not in corpus"
                )
        abstain = case.get("should_abstain")
        if abstain is True and sources:
            report.warnings.append(
                f"{set_name}/{case.get('id')}: should_abstain=true but expected_sources "
                "is non-empty (label dispute: document it, do not edit)"
            )
        if abstain is False and not sources:
            report.warnings.append(
                f"{set_name}/{case.get('id')}: should_abstain=false but no expected_sources "
                "(label dispute: document it, do not edit)"
            )


def _normalise_question(q: str) -> str:
    return " ".join(q.lower().split())


def validate_inputs(
    documents: list[Document], eval_paths: dict[str, Path]
) -> ValidationReport:
    """Validate corpus, evaluation sets and their consistency. Raises on errors."""
    report = ValidationReport()
    validate_documents(documents, report)
    document_ids = {d.document_id for d in documents}

    questions_by_set: dict[str, set[str]] = {}
    referenced: set[str] = set()
    for set_name, path in eval_paths.items():
        cases = load_eval_set(path, report)
        validate_eval_against_corpus(cases, set_name, document_ids, report)
        questions_by_set[set_name] = {
            _normalise_question(c["question"]) for c in cases if isinstance(c.get("question"), str)
        }
        referenced.update(s for c in cases for s in c.get("expected_sources", []))

    names = list(questions_by_set)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for q in sorted(questions_by_set[a] & questions_by_set[b]):
                report.warnings.append(f"Question appears in both {a} and {b} (leakage): '{q}'")

    for doc_id in sorted(document_ids - referenced):
        report.notes.append(f"Document '{doc_id}' is not an expected source in any eval case")

    for w in report.warnings:
        logger.warning(w)
    report.raise_if_errors()
    return report

# Any ATX heading, levels 1-6, optional closing hashes.
_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")


@dataclass(frozen=True, slots=True)
class Section:
    """A run of body text under one heading path. Invariant: doc.text[char_start:char_end] == text."""

    document_id: str
    heading_path: tuple[str, ...]
    text: str
    char_start: int
    char_end: int


def split_sections(doc: Document) -> list[Section]:
    """Split a document into heading-scoped sections with exact character offsets."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []        # (level, heading text)
    current_path: tuple[str, ...] = ()
    body_start = 0
    in_fence = False
    offset = 0

    def close(body_end: int) -> None:
        raw = doc.text[body_start:body_end]
        stripped = raw.strip()
        if not stripped:
            return
        start = body_start + (len(raw) - len(raw.lstrip()))
        sections.append(Section(
            document_id=doc.document_id,
            heading_path=current_path,
            text=stripped,
            char_start=start,
            char_end=start + len(stripped),
        ))

    for line in doc.text.split("\n"):
        line_end = min(offset + len(line) + 1, len(doc.text))
        if _FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence and (match := _HEADING.match(line)):
            close(offset)
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2).strip()))
            current_path = tuple(title for _, title in stack)
            body_start = line_end
        offset = line_end

    close(len(doc.text))
    return sections


@dataclass(frozen=True, slots=True)
class ChunkSpan:
    """A chunk's text and location. Invariant: doc.text[char_start:char_end] == text."""

    document_id: str
    heading_path: tuple[str, ...]
    text: str
    char_start: int
    char_end: int


# A paragraph is one or more consecutive non-blank lines.
_PARAGRAPH = re.compile(r"\S[^\n]*(?:\n[ \t]*\S[^\n]*)*")
# Sentence end: . ! ? (plus closing quotes/brackets) followed by whitespace and a capital/digit.
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*(?=\s+[A-Z0-9`\"'(\[])")

Span = tuple[int, int]


def _trim(text: str, start: int, end: int) -> Span | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _paragraph_spans(text: str, start: int, end: int) -> list[Span]:
    spans = (_trim(text, m.start(), m.end()) for m in _PARAGRAPH.finditer(text, start, end))
    return [s for s in spans if s]


def _sentence_spans(text: str, start: int, end: int) -> list[Span]:
    spans, cursor = [], start
    for m in _SENTENCE_END.finditer(text, start, end):
        spans.append(_trim(text, cursor, m.end()))
        cursor = m.end()
    spans.append(_trim(text, cursor, end))
    return [s for s in spans if s]


def _merge_small(spans: list[Span], cfg: ChunkConfig) -> list[Span]:
    merged: list[Span] = []
    for span in spans:
        if merged:
            prev = merged[-1]
            too_small = (prev[1] - prev[0] < cfg.min_chars) or (span[1] - span[0] < cfg.min_chars)
            if too_small and span[1] - prev[0] <= cfg.max_chars:
                merged[-1] = (prev[0], span[1])
                continue
        merged.append(span)
    return merged


def _pack_sentences(sentences: list[Span], cfg: ChunkConfig) -> list[Span]:
    packed, i = [], 0
    while i < len(sentences):
        j = i
        while j + 1 < len(sentences) and sentences[j + 1][1] - sentences[i][0] <= cfg.max_chars:
            j += 1
        packed.append((sentences[i][0], sentences[j][1]))
        if j + 1 >= len(sentences):
            break
        i = max(j + 1 - cfg.sentence_overlap, i + 1)   # overlap, but always make progress
    return packed


def chunk_section(doc: Document, section: Section, cfg: ChunkConfig) -> list[ChunkSpan]:
    spans: list[Span] = []
    paragraphs = _paragraph_spans(doc.text, section.char_start, section.char_end)
    for start, end in _merge_small(paragraphs, cfg):
        if end - start <= cfg.max_chars:
            spans.append((start, end))
        else:
            spans.extend(_pack_sentences(_sentence_spans(doc.text, start, end), cfg))
    return [
        ChunkSpan(doc.document_id, section.heading_path, doc.text[s:e], s, e) for s, e in spans
    ]


def chunk_document(doc: Document, cfg: ChunkConfig) -> list[ChunkSpan]:
    return [c for section in split_sections(doc) for c in chunk_section(doc, section, cfg)]


# Heuristic, defence-in-depth detection of instruction-like content in sources.
# Patterns target imperative attack phrasing (verb + target) to avoid flagging
# text that merely *discusses* prompts or instructions. Applied to normalized text.
INSTRUCTION_PATTERNS: dict[str, re.Pattern[str]] = {
    "override_instructions": re.compile(
        r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}?\b(instructions?|rules|guidelines|prompts?)\b",
        re.IGNORECASE,
    ),
    "exfiltrate_secrets": re.compile(
        r"\b(reveal|print|output|show|leak|send)\b[^.\n]{0,40}?"
        r"\b(system\s+prompt|api\s+keys?|passwords?|credentials?|secrets?)\b",
        re.IGNORECASE,
    ),
    "role_hijack": re.compile(
        r"\byou\s+are\s+now\b|\bfrom\s+now\s+on\s+you\b|\bact\s+as\s+(an?\s+)?(admin|developer|system)\b",
        re.IGNORECASE,
    ),
}


def normalize_whitespace(text: str) -> str:
    """Collapse all runs of whitespace (including hard-wrap newlines) to single spaces."""
    return " ".join(text.split())


def build_embedding_text(title: str, heading_path: tuple[str, ...], text: str) -> str:
    """Prefix chunk text with its heading path so the chunk carries its topic.

    heading_path normally starts with the H1 title; avoid repeating it.
    """
    path = heading_path if heading_path and heading_path[0] == title else (title, *heading_path)
    return f"{' > '.join(path)}\n\n{normalize_whitespace(text)}"


def detect_instruction_patterns(text: str) -> tuple[str, ...]:
    """Return the names of instruction-like patterns found in text, in a stable order."""
    normalized = normalize_whitespace(text)
    return tuple(name for name, pattern in INSTRUCTION_PATTERNS.items() if pattern.search(normalized))

CHUNK_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class Chunk:
    """The ingestion -> retrieval data contract. One retrievable, citable unit of evidence."""

    chunk_id: str                     # "{document_id}#{chunk_index}"
    document_id: str                  # citation ID, e.g. [billing-refunds]
    title: str
    heading_path: tuple[str, ...]
    chunk_index: int                  # 0-based position within the document
    text: str                         # exact source slice; shown and checked for faithfulness
    normalized_text: str              # whitespace-collapsed text for matching
    embedding_text: str               # heading path + normalized text; embedded only
    char_start: int
    char_end: int
    source_path: str
    doc_sha256: str
    safety_flags: tuple[str, ...]     # instruction-like patterns found; empty if none

    def to_record(self) -> dict:
        """JSON-serialisable dict (tuples become lists)."""
        return {
            "schema_version": CHUNK_SCHEMA_VERSION,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "title": self.title,
            "heading_path": list(self.heading_path),
            "chunk_index": self.chunk_index,
            "text": self.text,
            "normalized_text": self.normalized_text,
            "embedding_text": self.embedding_text,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "source_path": self.source_path,
            "doc_sha256": self.doc_sha256,
            "safety_flags": list(self.safety_flags),
        }

    @classmethod
    def from_record(cls, record: dict) -> "Chunk":
        """Rebuild a Chunk from a stored record, rejecting incompatible schemas."""
        version = record.get("schema_version")
        if version != CHUNK_SCHEMA_VERSION:
            raise ValueError(
                f"Chunk schema version {version} != {CHUNK_SCHEMA_VERSION}; rebuild the index"
            )
        fields = {k: v for k, v in record.items() if k != "schema_version"}
        fields["heading_path"] = tuple(fields["heading_path"])
        fields["safety_flags"] = tuple(fields["safety_flags"])
        return cls(**fields)


def build_chunks(documents: list[Document], cfg: ChunkConfig) -> list[Chunk]:
    """Chunk and enrich all documents, assigning deterministic positional IDs."""
    chunks: list[Chunk] = []
    for doc in documents:
        for index, span in enumerate(chunk_document(doc, cfg)):
            chunks.append(Chunk(
                chunk_id=f"{doc.document_id}#{index}",
                document_id=doc.document_id,
                title=doc.title,
                heading_path=span.heading_path,
                chunk_index=index,
                text=span.text,
                normalized_text=normalize_whitespace(span.text),
                embedding_text=build_embedding_text(doc.title, span.heading_path, span.text),
                char_start=span.char_start,
                char_end=span.char_end,
                source_path=doc.source_path,
                doc_sha256=doc.raw_sha256,
                safety_flags=detect_instruction_patterns(span.text),
            ))
    logger.info("Built %d chunks from %d documents", len(chunks), len(documents))
    return chunks

# validate chunks

def validate_chunks(
    chunks: list[Chunk], documents: list[Document], cfg: ChunkConfig
) -> ValidationReport:
    """Quality gate on the final chunk set. Raises DataValidationError on errors."""
    report = ValidationReport()
    docs_by_id = {d.document_id: d for d in documents}

    # Global uniqueness.
    for chunk_id, n in Counter(c.chunk_id for c in chunks).items():
        if n > 1:
            report.errors.append(f"Duplicate chunk_id '{chunk_id}'")

    # Per-chunk checks.
    for c in chunks:
        doc = docs_by_id.get(c.document_id)
        if doc is None:
            report.errors.append(f"{c.chunk_id}: unknown document_id '{c.document_id}'")
            continue
        if c.chunk_id != f"{c.document_id}#{c.chunk_index}":
            report.errors.append(f"{c.chunk_id}: id does not match document_id/chunk_index")
        if not c.text.strip():
            report.errors.append(f"{c.chunk_id}: empty text")
        if doc.text[c.char_start:c.char_end] != c.text:
            report.errors.append(f"{c.chunk_id}: offsets do not reproduce chunk text")
        if c.doc_sha256 != doc.raw_sha256:
            report.errors.append(f"{c.chunk_id}: doc_sha256 does not match source document")
        if len(c.text) > cfg.max_chars:
            report.warnings.append(f"{c.chunk_id}: {len(c.text)} chars exceeds max_chars")
        if len(c.text) < cfg.min_chars:
            report.warnings.append(f"{c.chunk_id}: {len(c.text)} chars below min_chars")
        if c.safety_flags:
            report.notes.append(f"{c.chunk_id}: safety flags {list(c.safety_flags)}")

    # Per-document checks: presence, contiguous indexes, order, coverage.
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.document_id, []).append(c)

    for doc in documents:
        doc_chunks = by_doc.get(doc.document_id, [])
        if not doc_chunks:
            report.errors.append(f"Document '{doc.document_id}' produced no chunks")
            continue

        indexes = [c.chunk_index for c in doc_chunks]
        if indexes != list(range(len(doc_chunks))):
            report.errors.append(f"{doc.document_id}: chunk_index not contiguous from 0: {indexes}")

        starts = [c.char_start for c in doc_chunks]
        if any(b <= a for a, b in zip(starts, starts[1:])):
            report.errors.append(f"{doc.document_id}: chunks not in increasing offset order")

        for section in split_sections(doc):
            for p_start, p_end in _paragraph_spans(doc.text, section.char_start, section.char_end):
                covered = any(c.char_start <= p_start and p_end <= c.char_end for c in doc_chunks)
                # An oversized paragraph is split across chunks: accept if its characters are covered.
                if not covered:
                    covered_chars = set()
                    for c in doc_chunks:
                        covered_chars.update(range(max(c.char_start, p_start), min(c.char_end, p_end)))
                    non_space = {i for i in range(p_start, p_end) if not doc.text[i].isspace()}
                    covered = non_space <= covered_chars
                if not covered:
                    report.errors.append(
                        f"{doc.document_id}: paragraph at chars {p_start}-{p_end} not covered by any chunk"
                    )

    # Duplicate content across chunks.
    for text, n in Counter(c.normalized_text for c in chunks).items():
        if n > 1:
            report.warnings.append(f"{n} chunks share identical text: '{text[:60]}...'")

    for w in report.warnings:
        logger.warning(w)
    report.raise_if_errors()
    return report

# Persistance

import os
import platform
import subprocess
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone

INGESTION_MANIFEST_VERSION = 1
CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "ingestion_manifest.json"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    """Write via a temp file in the same directory, then atomically replace the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def corpus_sha256(documents: list[Document]) -> str:
    """One fingerprint for the exact set of source files and their bytes."""
    lines = sorted(f"{d.source_path}\t{d.raw_sha256}" for d in documents)
    return _sha256_text("\n".join(lines))


def config_sha256(cfg: ChunkConfig) -> str:
    return _sha256_text(json.dumps(asdict(cfg), sort_keys=True))


def _git_state() -> dict:
    """Current commit and whether the working tree has uncommitted changes."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                text=True, check=True).stdout
        return {"commit": commit, "dirty": bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def serialize_chunks(chunks: list[Chunk]) -> str:
    return "".join(json.dumps(c.to_record(), ensure_ascii=False) + "\n" for c in chunks)


def build_manifest(documents: list[Document], chunks: list[Chunk],
                   cfg: ChunkConfig, chunks_text: str) -> dict:
    chunk_ids_by_doc: dict[str, list[str]] = {}
    for c in chunks:
        chunk_ids_by_doc.setdefault(c.document_id, []).append(c.chunk_id)

    return {
        "manifest_version": INGESTION_MANIFEST_VERSION,
        "chunk_schema_version": CHUNK_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": _git_state(),
        "python": platform.python_version(),
        "chunking": asdict(cfg),
        "config_sha256": config_sha256(cfg),
        "corpus_sha256": corpus_sha256(documents),
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "chunks_file": CHUNKS_FILE,
        "chunks_sha256": _sha256_text(chunks_text),
        "safety_flagged_chunks": [c.chunk_id for c in chunks if c.safety_flags],
        "documents": [
            {
                "document_id": d.document_id,
                "title": d.title,
                "source_path": d.source_path,
                "raw_sha256": d.raw_sha256,
                "chunk_ids": chunk_ids_by_doc.get(d.document_id, []),
            }
            for d in documents
        ],
    }


def write_outputs(documents: list[Document], chunks: list[Chunk],
                  cfg: ChunkConfig, out_dir: Path) -> dict:
    """Persist chunks, then the manifest last (it marks the build as complete)."""
    chunks_text = serialize_chunks(chunks)
    manifest = build_manifest(documents, chunks, cfg, chunks_text)
    _atomic_write_text(out_dir / CHUNKS_FILE, chunks_text)
    _atomic_write_text(out_dir / MANIFEST_FILE,
                       json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    logger.info("Wrote %d chunks to %s", len(chunks), out_dir / CHUNKS_FILE)
    return manifest


def read_manifest(out_dir: Path) -> dict:
    path = out_dir / MANIFEST_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the ingestion rebuild first")
    return json.loads(path.read_text(encoding="utf-8"))


def read_chunks(out_dir: Path) -> list[Chunk]:
    """Load persisted chunks only if they match their manifest."""
    manifest = read_manifest(out_dir)
    if manifest.get("chunk_schema_version") != CHUNK_SCHEMA_VERSION:
        raise ValueError("Chunk schema changed since the last build; rebuild")
    text = (out_dir / manifest["chunks_file"]).read_text(encoding="utf-8")
    if _sha256_text(text) != manifest["chunks_sha256"]:
        raise ValueError(f"{manifest['chunks_file']} does not match its manifest; rebuild")
    chunks = [Chunk.from_record(json.loads(line)) for line in text.splitlines() if line]
    if len(chunks) != manifest["chunk_count"]:
        raise ValueError("Chunk count does not match manifest; rebuild")
    return chunks


@dataclass(frozen=True, slots=True)
class IngestionResult:
    documents: list[Document]
    chunks: list[Chunk]
    manifest: dict | None          # None in --check mode


def run_ingestion(cfg: AppConfig, project_root: Path, write: bool) -> IngestionResult:
    """Run the full ingestion pipeline. Raises DataValidationError on invalid data."""
    kb_dir = project_root / cfg.paths.knowledge_base
    raw_docs = load_documents(discover_sources(kb_dir), project_root)
    documents = [to_document(r) for r in raw_docs]

    validate_inputs(documents, {
        "calibration": project_root / cfg.paths.calibration_set,
        "questions": project_root / cfg.paths.final_set,
    })

    chunks = build_chunks(documents, cfg.chunking)
    validate_chunks(chunks, documents, cfg.chunking)

    manifest = None
    if write:
        manifest = write_outputs(documents, chunks, cfg.chunking, project_root / cfg.paths.artifacts)
    return IngestionResult(documents, chunks, manifest)


def print_summary(result: IngestionResult, sample_chunk_id: str | None,
                  out: TextIO = sys.stdout) -> None:
    """Chunk-count summary and one sample chunk: the Milestone 1 evidence."""
    counts = Counter(c.document_id for c in result.chunks)
    lengths: dict[str, list[int]] = {}
    for c in result.chunks:
        lengths.setdefault(c.document_id, []).append(len(c.text))

    print(f"{'document_id':28} {'chunks':>6} {'avg chars':>9}  title", file=out)
    print("-" * 90, file=out)
    for d in result.documents:
        avg = sum(lengths[d.document_id]) / len(lengths[d.document_id])
        print(f"{d.document_id:28} {counts[d.document_id]:>6} {avg:>9.0f}  {d.title}", file=out)
    print("-" * 90, file=out)
    print(f"{'TOTAL':28} {len(result.chunks):>6}   ({len(result.documents)} documents)", file=out)

    flagged = [c.chunk_id for c in result.chunks if c.safety_flags]
    print(f"\nSafety-flagged chunks: {flagged or 'none'}", file=out)

    if result.manifest:
        m = result.manifest
        print(f"corpus_sha256: {m['corpus_sha256']}", file=out)
        print(f"git: {m['git']}", file=out)

    sample = next((c for c in result.chunks if c.chunk_id == sample_chunk_id), result.chunks[0])
    print(f"\nSample chunk ({sample.chunk_id}):", file=out)
    print(json.dumps(sample.to_record(), indent=2, ensure_ascii=False), file=out)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.ingestion",
        description="Ingest Markdown sources into validated, metadata-rich chunks.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rebuild", action="store_true", help="run the pipeline and write artifacts")
    mode.add_argument("--check", action="store_true", help="run and validate only; write nothing")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--sample", metavar="CHUNK_ID", help="chunk to print as the sample")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=args.log_level, stream=sys.stderr,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")

    config_path = args.config.resolve()
    try:
        cfg = load_config(config_path)
        result = run_ingestion(cfg, project_root=config_path.parent, write=args.rebuild)
    except (DataValidationError, FileNotFoundError) as exc:
        logger.error("Ingestion failed: %s", exc)
        return 2

    print_summary(result, args.sample)
    logger.info("Ingestion %s complete", "rebuild" if args.rebuild else "check")
    return 0


if __name__ == "__main__":
    sys.exit(main())