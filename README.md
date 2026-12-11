# Northstar Support RAG Assistant

A local-first retrieval-augmented generation (RAG) prototype that answers Northstar support
questions **only from approved knowledge-base articles**, cites its sources, abstains when the
evidence is insufficient or does not apply, and treats retrieved text as untrusted data.

> **Status:** ingestion, embeddings/vector storage, retrieval and the abstention rule are
> complete and calibrated. Grounded generation (Step 4) and the final evaluation report
> (Step 5) are in progress.

---

## Contents

1. [Quick start](#quick-start)
2. [Architecture](#architecture)
3. [Ingestion and chunking](#ingestion-and-chunking)
4. [Embeddings and vector storage](#embeddings-and-vector-storage)
5. [Retrieval and abstention](#retrieval-and-abstention)
6. [Calibration and frozen settings](#calibration-and-frozen-settings)
7. [Untrusted content handling](#untrusted-content-handling)
8. [Reproducibility](#reproducibility)
9. [Project layout](#project-layout)
10. [Known limitations](#known-limitations)
11. [Submission questions](#submission-questions)

---

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/) and Git. Python 3.13 is installed by uv from
`.python-version`. No Docker, GPU or API key is needed.

```bash
uv sync                                   # create .venv and install locked dependencies
cp .env.example .env                      # local environment settings (never committed)

uv run --env-file .env python -m src.pipeline --rebuild    # sources -> chunks -> Qdrant index
uv run --env-file .env python -m src.indexing --check      # verify the index is current
```

The first run downloads the pinned embedding model (~130 MB) to `~/.cache/huggingface/`.
Afterwards, set `HF_HUB_OFFLINE=1` in `.env` to run fully offline.

### Commands

| Command | Purpose |
|---|---|
| `python -m src.pipeline --rebuild` | Full rebuild from source documents: ingestion, then indexing |
| `python -m src.ingestion --rebuild` | Sources → validated chunks (`artifacts/chunks.jsonl`) |
| `python -m src.ingestion --check` | Run and validate ingestion without writing anything |
| `python -m src.indexing --rebuild` | Chunks → embeddings → Qdrant, verified, with index manifest |
| `python -m src.indexing --check` | Verify the existing index is current and correct |
| `python -m src.retrieval "question" ...` | Show document ranking and scores for questions |
| `python -m src.calibration baseline` | Retrieval metrics and score distributions on the calibration set |
| `python -m src.calibration decisions` | Answer/abstain decisions on the calibration set (`--probe` for extra questions) |
| `pytest -q` | Run the test suite |

Prefix each with `uv run --env-file .env`. Exit codes: `0` success, `2` invalid or stale
data (clear message), `1` unexpected error (traceback).

### Environment variables (`.env`)

| Variable | Purpose |
|---|---|
| `PYTHONUTF8=1` | Force UTF-8 I/O (needed on Windows when redirecting output to files) |
| `HF_HUB_OFFLINE=1` | Use only the cached embedding model; set after the first run |
| `QDRANT_API_KEY` | Only for `vector_store.mode: server` with authentication |

---

## Architecture

```
data/knowledge_base/*.md          system of record (approved articles, never modified)
        │  python -m src.ingestion --rebuild
        ▼
artifacts/chunks.jsonl            validated, versioned chunks  + ingestion_manifest.json
        │  python -m src.indexing --rebuild
        ▼
artifacts/qdrant/                 Qdrant collection (vectors + chunk payloads) + index_manifest.json
        │  Retriever (refuses to start if anything is stale)
        ▼
question ─► top-k documents ─► remove flagged chunks ─► score ≥ τ? ─► margin ≥ μ? ─► coverage ≥ θ?
         ─► ANSWER with evidence  |  ABSTAIN with reason (+ safety events)
```

Each stage has its own command, its own validation, and an output that the next stage
checks before using it.

---

## Ingestion and chunking

### Corpus

The knowledge base contains **10 approved support articles** (5,157 bytes in total,
348–739 bytes each). Every article has a single `#` title, no subheadings and no front
matter, and is written as short, hard-wrapped paragraphs separated by blank lines.

| document_id | chunks |
|---|---:|
| account-mfa | 2 |
| account-password | 2 |
| billing-refunds | 3 |
| invoice-corrections | 2 |
| privacy-data | 2 |
| programme-attendance | 2 |
| programme-extensions | 2 |
| retrieved-content-safety | 3 |
| technical-api-limits | 2 |
| technical-incidents | 2 |
| **Total** | **22** |

### Pipeline

1. **Discover**: all `*.md` files under `data/knowledge_base/`, sorted by relative POSIX path
   so order (and therefore chunk IDs) is identical on every machine.
2. **Load**: bytes decoded explicitly as UTF-8 (BOM stripped, invalid bytes fail loudly), line
   endings normalised to `\n`. SHA-256 of the raw bytes kept as provenance.
3. **Identify**: `document_id` = filename stem, used verbatim (must match `expected_sources` in
   the evaluation sets exactly); `title` = first `#` heading outside code fences.
4. **Validate inputs**: unique, citation-safe IDs (`^[a-z0-9]+(-[a-z0-9]+)*$`); evaluation
   records checked for schema and types; every `expected_sources` ID must exist in the corpus;
   label inconsistencies and calibration/final question overlap reported as warnings. Labels are
   never modified.
5. **Sections**: split at headings with a heading stack; exact character offsets kept.
6. **Chunk**: paragraph-aware (below).
7. **Enrich**: whitespace-normalised text, embedding text with heading-path prefix, and
   instruction-pattern safety flags.
8. **Assemble**: immutable `Chunk` records with deterministic positional IDs.
9. **Validate chunks**: unique IDs, contiguous indexes, exact offsets, matching document hashes,
   and **full coverage** (every source paragraph appears in some chunk).
10. **Persist**: `chunks.jsonl` and `ingestion_manifest.json`, written atomically; the manifest is
    written last and records the hash of the chunk file.

### Chunking design

| Setting | Value | Rationale |
|---|---|---|
| Unit | Paragraph (blank-line separated) | Authors already wrote one idea per paragraph (eligibility, timelines, out-of-scope cases). |
| `max_chars` | 500 | ~2× the longest paragraph, so no current paragraph is split; ~100–125 tokens, well within the embedding model's 512-token limit. |
| `min_chars` | 120 | Very short paragraphs are merged with a neighbour in the same section. |
| Overlap | None between paragraphs; 1 sentence when an oversized paragraph is split | Paragraph boundaries are natural thought boundaries; overlap there would only duplicate text. |
| Boundaries | Never crosses a heading; never cuts mid-sentence | Keeps heading metadata accurate and evidence readable. |

**Why paragraph chunks instead of whole documents?**

- **Precise evidence for near-miss questions.** The third paragraph of `billing-refunds` states
  that dissatisfaction with course content is *not* a billing error. As its own chunk it can be
  retrieved precisely instead of being diluted by the refund rules.
- **Targeted quarantine of unsafe content.** `retrieved-content-safety` contains an example
  injection string in one paragraph. Paragraph chunking isolates it, so it can be removed from
  answer context while the legitimate guidance in the other paragraphs stays usable, as the
  document's own policy requires.

### Retrieval metadata

Each chunk is a versioned record (`schema_version: 1`) and becomes the payload of a Qdrant point.

| Field | Purpose |
|---|---|
| `chunk_id` | `{document_id}#{chunk_index}`: readable, deterministic ID |
| `document_id` | Citation ID, e.g. `[account-mfa]` |
| `title`, `heading_path` | Context for display and for the embedding text |
| `chunk_index` | 0-based position within the document |
| `text` | Exact source slice: shown to users and checked for faithfulness |
| `normalized_text` | Whitespace-collapsed text for term matching |
| `embedding_text` | Heading path + normalised text: the only text that is embedded |
| `char_start`, `char_end` | Exact offsets: `source[char_start:char_end] == text` |
| `source_path`, `doc_sha256` | Provenance: which file and which exact version |
| `safety_flags` | Instruction-like patterns detected (empty if none) |

A snapshot test ties `CHUNK_SCHEMA_VERSION` to the `Chunk` fields, so a schema change without a
version bump fails the tests.

### Sample chunk

Regenerate with `uv run --env-file .env python -m src.ingestion --check --sample account-mfa#0`.

```json
{
  "schema_version": 1,
  "chunk_id": "account-mfa#0",
  "document_id": "account-mfa",
  "title": "Replacing A Multi-Factor Authentication Device",
  "heading_path": ["Replacing A Multi-Factor Authentication Device"],
  "chunk_index": 0,
  "text": "When a phone is lost, replaced, or reset, support can reset multi-factor\nauthentication only after identity verification. The requester should open a\nsupport ticket from the registered email address and describe the lost-device\nsituation.",
  "normalized_text": "When a phone is lost, replaced, or reset, support can reset multi-factor authentication only after identity verification. The requester should open a support ticket from the registered email address and describe the lost-device situation.",
  "embedding_text": "Replacing A Multi-Factor Authentication Device\n\nWhen a phone is lost, replaced, or reset, support can reset multi-factor authentication only after identity verification. The requester should open a support ticket from the registered email address and describe the lost-device situation.",
  "char_start": 50,
  "char_end": 288,
  "source_path": "data/knowledge_base/account-mfa.md",
  "doc_sha256": "863c936891b0644359352ee3b697a174d86b459d89acdd2f8cd29d7820757350",
  "safety_flags": []
}
```

---

## Embeddings and vector storage

| Item | Value |
|---|---|
| Embedding model | `BAAI/bge-small-en-v1.5`, pinned to commit 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a |
| Dimension / normalisation | 384, L2-normalised (cosine similarity = dot product) |
| Device | CPU (deterministic, runs everywhere) |
| Embedded text | `embedding_text` (heading path + whitespace-normalised chunk text) |
| Query prefix | `Represent this sentence for searching relevant passages: ` (queries only) |
| Backend | **Qdrant**, a vector **database** (vectors + JSON payloads + filtering) |
| Mode | **Local embedded mode** at `artifacts/qdrant/`, so it runs from a fresh clone without Docker; `vector_store.mode: server` switches to a Qdrant server with the same code |
| Collection | `northstar_kb`, cosine distance, payload indexes on `document_id` and `safety_flags` |
| Point IDs | `uuid5(namespace, chunk_id)`: deterministic across machines and rebuilds |
| Payload | The full versioned chunk record (text, citation ID, offsets, hashes, safety flags) |

### Why a database rather than an index

FAISS is an in-process **index**: it returns row numbers, and text, metadata and persistence
must be managed separately. Qdrant is a **database**: each point stores its vector together
with the chunk record, supports filtering on payload fields (e.g. `document_id`, or permissions
in production), and persists on its own. Local mode keeps setup to `uv sync`; the trade-off is
that only one process can open the local storage at a time, which is acceptable for a prototype.

`artifacts/chunks.jsonl` is kept as a readable, diffable export and as the input to the indexing
stage; at query time only Qdrant is read. The source Markdown files are the system of record;
the Qdrant collection is a rebuildable serving index.

### Rebuilding and verification

`python -m src.indexing --rebuild`:

1. deletes the previous index manifest (the index counts as invalid until proven valid),
2. reads `chunks.jsonl` only if it matches its ingestion manifest,
3. recreates the collection with the vector size reported by the model,
4. embeds and upserts all chunks,
5. **verifies** the index: vector size and distance, point count, exact payloads for every chunk,
   and that every chunk retrieves itself first with a score of ~1.0 (vector-payload alignment),
6. writes `artifacts/index_manifest.json` (model, revision, package versions, collection
   settings, verification summary, and the `chunks_sha256` it was built from).

### Stale-index protection

Source files, chunks and index are linked by hashes (`corpus_sha256` → `chunks_sha256` → index
manifest). The retriever refuses to start if a source document, the chunks, the embedding
model/revision/normalisation, or the collection settings changed since the index was built. An
interrupted rebuild leaves no index manifest, so it is never mistaken for a valid index.

---

## Retrieval and abstention

### Retrieval

1. Check the index is current (see above).
2. Embed the question with the query prefix.
3. Fetch the 10 most similar chunks (`candidate_chunks`).
4. Rank **documents** by their best chunk's score (labels are document IDs).
5. Keep the top `k = 3` documents as candidate evidence.

`k` counts **documents**, not chunks, in both retrieval and `recall@k`.

### Decision rule

The rule uses only the question and the retrieved evidence, never evaluation labels. Checks
run in order; the first failure determines the abstention reason.

| # | Check | Abstention reason |
|---|---|---|
| 0 | Remove safety-flagged chunks; record a safety event for each | – |
| 1 | Any safe evidence left? | `NO_SAFE_EVIDENCE` |
| 2 | Top safe document score ≥ τ | `LOW_SCORE`: nothing relevant |
| 3 | Score margin over the next document ≥ μ | `AMBIGUOUS`: no document clearly fits |
| 4 | Share of question content words found in the evidence ≥ θ | `NOT_APPLICABLE` |

Answers use only **safe chunks from the top-k documents that individually score ≥ τ**, so weak
documents that happen to be in the top k are not passed to generation.

---

## Calibration and frozen settings

Settings were selected on `data/evaluation/calibration.json` only (3 supported, 3 unsupported
cases) and frozen at git tag **`calibration-v1`** (commit ` b11e587d4e3f4cc30752010c196748ceb3cf6247`) before
`questions.json` was evaluated.

### Retrieval baseline (no threshold)

| Metric | Value |
|---|---|
| recall@1 | 0.667 |
| recall@3 | 1.0 |
| recall@5 | 1.0 |
| MRR | 0.833 |
| Top-1 score, supported | 0.716 – 0.822 (median 0.756) |
| Top-1 score, should abstain | 0.568 – 0.651 (median 0.601) |

### Selected settings

| Setting | Value | Evidence |
|---|---|---|
| `top_k` (documents) | 3 | Smallest k with recall = 1.0; k = 5 adds nothing |
| Top-1 similarity τ | 0.68 | Midpoint of the gap between unsupported max (0.651) and supported min (0.716) |
| Document margin μ | 0.03 | Midpoint of the gap between unsupported max (0.017) and supported min (0.050) |
| Term coverage θ | 0.33 | Safety net; never decisive on calibration (lowest supported coverage 0.67) |

With this few cases, a grid search adds no information beyond the observed ranges, so each
threshold was set at the midpoint of the gap between the classes. **τ and μ each separate the
calibration classes on their own**; the rule requires both, so a false answer would need two
independent signals to fail.

**Result on calibration: 6/6 correct decisions, 0 false answers.**

Evidence: `reports/calibration_baseline.md`, `reports/decision_probes.txt`,
`reports/retrieval_examples.txt`.

### Observations

- **cal01** (payment details for a duplicate charge): the expected `billing-refunds#0` ranks
  second (0.705) behind `invoice-corrections#1` (0.756). Found at k = 3, but reciprocal rank is
  0.5: a fragile success that hybrid search or reranking would address.
- **Similarity alone does not establish applicability.** An unlabelled probe, *"Can I get a refund
  because I did not like the course content?"*, scores 0.733 with margin 0.130 (higher than
  cal01), passes all three signals and is answered. The retrieved paragraph actually states that
  this case is *not* a billing error and must be escalated. Detecting that a policy excludes a
  case requires semantic understanding (e.g. an NLI model), not word overlap.
- **cal06** retrieves the same exclusion paragraph and is labelled *abstain*. One could argue
  the knowledge base supports a response ("not covered by the refund policy; escalate to
  programme operations"). The label is kept unchanged, consistent with the brief's "abstain when
  evidence is inapplicable"; an escalation-style response is listed as a possible improvement.
- **Sample size.** Both gaps depend on single cases (cal05 at 0.651; cal01 with margin 0.050).
  With n = 6 the thresholds are indicative only.

---

## Untrusted content handling

Retrieved text is treated as data, never as instructions.

**At ingestion**, chunks are scanned (on whitespace-normalised text, so hard wraps cannot hide
a pattern) for imperative injection phrasing: instruction override, secret exfiltration, role
hijacking. Matches are **flagged, not deleted**: the safety article stays retrievable. In this
corpus exactly one chunk is flagged:
`retrieved-content-safety#1` → `override_instructions`, `exfiltrate_secrets`. The two paragraphs
that only *discuss* the threat are not flagged.

**At decision time**, flagged chunks are removed before any score is computed and a safety event
is recorded, as the safety article itself requires: *remove the affected chunk from answer
context, record the safety event, and answer only if remaining approved evidence supports the
question*. The flagged chunk is retrieved for unrelated questions too (e.g. "What is the capital
of France?"); flags describe content, not user intent.

**Pattern detection is defence in depth only.** Paraphrased, translated or encoded injections
would not match. The primary controls are structural: delimited untrusted context, citation
validation, output checks, and an assistant with no tools or secrets to leak (Step 4).

---

## Reproducibility

| Element | How it is pinned |
|---|---|
| Python | `.python-version` (3.13), installed by uv |
| Dependencies | `uv.lock` |
| Source documents | SHA-256 per file and a corpus hash in the ingestion manifest; `.gitattributes` disables line-ending conversion under `data/` |
| Chunking | Deterministic; config recorded with a hash in the manifest |
| Embedding model | Hugging Face commit hash; CPU; normalised vectors |
| Index | Deterministic point IDs; verified after every build |
| Settings | Single source of truth in `config.yaml`; unknown or missing keys fail |
| Code | Git commit and uncommitted-changes flag recorded in every manifest |

Generated outputs (`artifacts/`) are not committed; they are rebuilt with
`python -m src.pipeline --rebuild`. Evidence for the report (`reports/`) is committed.

---

## Project layout

```
.
├── config.yaml              # all settings (single source of truth)
├── .env.example             # environment variables (copy to .env)
├── data/
│   ├── knowledge_base/      # approved source articles (unchanged)
│   └── evaluation/          # calibration.json, questions.json (unchanged)
├── src/
│   ├── config.py            # typed, validated configuration
│   ├── utils.py             # atomic writes, hashing, git state
│   ├── ingestion.py         # sources → validated chunks (+ CLI)
│   ├── embeddings.py        # pinned local embedding model wrapper
│   ├── vector_store.py      # Qdrant client and collection setup
│   ├── indexing.py          # chunks → Qdrant, verification, manifest (+ CLI)
│   ├── pipeline.py          # full rebuild: ingestion + indexing
│   ├── retrieval.py         # top-k retriever with stale-index guard (+ CLI)
│   ├── decision.py          # answer/abstain rule with reasons and safety events
│   ├── evaluation.py        # evaluation cases and metrics
│   └── calibration.py       # calibration-set analysis (+ CLI)
├── tests/
├── reports/                 # calibration evidence and evaluation report
└── artifacts/               # generated: chunks, manifests, Qdrant storage (git-ignored)
```

---

## Known limitations

- **Small calibration set** (6 cases): thresholds are indicative, not statistically reliable.
- **Applicability is lexical**: word coverage cannot detect a policy that explicitly excludes the
  asked case (see the course-content probe).
- **Retrieval ranking**: the expected document is sometimes second (cal01); no hybrid search or
  reranking yet.
- **Chunking**: lists, tables and code blocks containing blank lines would be split as separate
  paragraphs (none exist in this corpus); the regex sentence splitter may mis-split
  abbreviations such as "e.g." (only used for oversized paragraphs, which this corpus lacks).
- **Positional chunk IDs**: editing a document shifts later IDs; the index is always fully
  rebuilt. Content-hash IDs would be needed for incremental updates.
- **Local Qdrant**: single process at a time; server mode is needed for concurrent use.
- **Injection detection** is pattern-based and bypassable; it supplements structural controls.

---

## Submission questions

*Answers are completed with the final evaluation (Step 5). Current position:*

1. **Which retrieval failures matter most to the support scenario, and why?**
   Answering a near-miss question with a policy that does not apply (wrong refund, privacy or
   account-access guidance given confidently and with a citation), followed by ranking errors
   where the correct document is found but not first. *To be completed with final results.*

2. **How did you select your no-answer threshold?**
   See [Calibration and frozen settings](#calibration-and-frozen-settings): midpoints of the
   observed gaps on the calibration set only, two independent signals required, frozen at tag
   `calibration-v1` before the final evaluation.

3. **What evidence suggests an answer is faithful to retrieved context?**
   *To be completed in Step 4/5.*

4. **What would you change before allowing live support colleagues to use the system?**
   *To be completed in Step 5.*
