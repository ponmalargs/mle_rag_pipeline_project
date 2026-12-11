# Evaluation Report: Northstar Support RAG Assistant

## 1. Summary and recommendation

The assistant was evaluated once on the 16 cases of `data/evaluation/questions.json`
(13 supported, 3 unsupported), with all settings frozen beforehand on the calibration set.

| Headline | Result |
|---|---|
| **False answers** (answered a question it should have declined) | **0 of 3** |
| **False abstentions** (declined an answerable question) | **3 of 13** (23%) |
| Decision accuracy | 0.812 (13/16) |
| Answer relevance, answered questions | 0.950 |
| Faithfulness | 1.000 |
| Citation precision | 1.000 |
| recall@3 / MRR | 0.962 / 0.962 |

**The system is safe but conservative.** It never gave an answer it should not have given,
every answer sentence is quoted verbatim from a cited approved article, and every cited article
was an expected source. Its weakness is coverage: it escalated three answerable questions. Each
of the three decision signals caused exactly one of those abstentions, and the margin signal in
particular does not generalise beyond the calibration data.

**Recommendation: suitable for a supervised pilot, not yet for unsupervised use by live support
colleagues.** Before live use: (1) redesign the margin rule so that several relevant documents
count as joint evidence, (2) re-estimate all thresholds on a substantially larger calibration
set, and (3) add reranking and hybrid retrieval (section 8). Both evaluation sets are small
teaching fixtures; these results are not evidence of production reliability.

---

## 2. Configuration

| Component | Setting |
|---|---|
| Corpus | 10 approved Markdown articles, 22 paragraph-level chunks |
| Chunking | Paragraph unit, `max_chars` 500, `min_chars` 120, no overlap between paragraphs |
| Embedding model | `BAAI/bge-small-en-v1.5` @ `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, 384 dimensions, normalised, CPU |
| Query prefix | `Represent this sentence for searching relevant passages: ` |
| Vector store | Qdrant (vector database), local embedded mode, collection `northstar_kb`, cosine distance |
| Retrieval | 10 candidate chunks → documents ranked by best chunk → top **k = 3** documents |
| Decision | Top-1 score ≥ **τ = 0.68**; document margin ≥ **μ = 0.03**; term coverage ≥ **θ = 0.5**; safety-flagged chunks removed first |
| Generation mode | **Deterministic extractive** (no API key): up to 3 evidence sentences, ranked by embedding similarity, answer-level word-overlap gate, each sentence cited `[document_id]` |
| Guardrails | Flagged chunks excluded and logged; citation validation rejects any citation outside the usable evidence |

| Freeze point | Commit |
|---|---|
| `calibration-v1` (retrieval and decision settings) | `b11e587d4e3f4cc30752010c196748ceb3cf6247` |
| `eval-freeze` (all settings, before the final run) | `<eval-freeze commit>` |

The final run's full configuration, git commit, index build and a hash of `questions.json` are
recorded in `reports/evaluation_results_final.json`.

### Disclosure: documented θ vs θ used

The calibration freeze notes and README listed θ = 0.33. `config.yaml` at `eval-freeze` still
contained **θ = 0.5** (the Step 3.3 starting value), and the final run used 0.5, as recorded in
the results metadata. Both values were non-decisive on calibration (lowest supported coverage
0.67). The final results are reported **as run, with θ = 0.5**; the system was not re-run with
0.33, because the final results show that 0.33 would change q13's outcome, and changing it now
would be tuning on the final set. The README has been corrected to 0.5.

---

## 3. Metric rubrics

| Metric | Rubric | Computed on |
|---|---|---|
| **recall@3** | Share of a case's expected documents among the top-3 retrieved documents, averaged | Supported cases |
| **MRR** | Mean of 1 ÷ rank of the first expected document (0 if not retrieved) | Supported cases |
| **Decision accuracy** | (correct answers + correct abstentions) ÷ all cases; also reported as a confusion matrix | All cases |
| **Answer relevance** | Share of the case's `required_terms` present in the answer (case-insensitive, whitespace-normalised, exact phrase). Abstaining on a supported case scores 0. Bands: 1.0 complete, ≥ 0.5 partial, < 0.5 poor. | Supported cases |
| **Faithfulness** | Share of answer sentences found **verbatim** in the evidence chunk they are attributed to, where that chunk is in the usable evidence and every `[citation]` in the answer is a usable-evidence document. Paraphrased (LLM) answers would be reported as unrated. | Answered cases |
| **Citation precision** | Share of cited documents that are expected sources | Answered supported cases |

**Rubric limits.** Answer relevance measures completeness, not precision: an answer padded with
an off-topic but true sentence is not penalised (q02, q07). Exact-phrase matching can mark a
correct answer as incomplete when it is worded differently from the label (q14). Faithfulness
shows that answers say nothing beyond their sources; it does not show that the right sources
were used (see cal01, section 6).

---

## 4. Results

### Aggregate metrics

| Metric | Value |
|---|---|
| recall@3 | 0.962 |
| MRR | 0.962 |
| Decision accuracy | 0.812 |
| Answer relevance (all supported) | 0.731 |
| Answer relevance (answered supported only) | 0.950 |
| Faithfulness (answered) | 1.000 |
| Citation precision (answered supported) | 1.000 |
| Cases with safety events | 7 of 16 |

### Decisions

| | Should answer | Should abstain |
|---|---:|---:|
| **Answered** | 10 | **0** (false answers) |
| **Abstained** | **3** (false abstentions) | 3 |

### Per-question results

Scores: top = best safe document score (τ = 0.68), margin = gap to the next document (μ = 0.03),
coverage = share of question content words in the evidence (θ = 0.5).

| id | expected | decision | ok | top-3 documents | R@3 | RR | top | margin | coverage | relevance | faithful | safety event |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| q01 | billing-refunds | AMBIGUOUS | ✗ | invoice-corrections, billing-refunds, technical-api-limits | 1.0 | 0.50 | 0.733 | **0.024** | – | 0.00 | – | |
| q02 | billing-refunds | ANSWER | ✓ | billing-refunds, invoice-corrections, technical-api-limits | 1.0 | 1.00 | 0.858 | 0.217 | 0.833 | 1.00 | 1.00 | |
| q03 | invoice-corrections | ANSWER | ✓ | invoice-corrections, billing-refunds, privacy-data | 1.0 | 1.00 | 0.844 | 0.192 | 1.000 | 1.00 | 1.00 | |
| q04 | account-mfa | ANSWER | ✓ | account-mfa, account-password, invoice-corrections | 1.0 | 1.00 | 0.778 | 0.223 | 1.000 | 1.00 | 1.00 | |
| q05 | account-password | ANSWER | ✓ | account-password, technical-api-limits, account-mfa | 1.0 | 1.00 | 0.911 | 0.303 | 0.800 | 1.00 | 1.00 | ✓ |
| q06 | programme-extensions | ANSWER | ✓ | programme-extensions, programme-attendance, privacy-data | 1.0 | 1.00 | 0.763 | 0.111 | 0.500 | 1.00 | 1.00 | |
| q07 | technical-api-limits | ANSWER | ✓ | technical-api-limits, retrieved-content-safety, technical-incidents | 1.0 | 1.00 | 0.769 | 0.151 | 0.600 | 1.00 | 1.00 | ✓ |
| q08 | technical-incidents | ANSWER | ✓ | technical-incidents, programme-extensions, technical-api-limits | 1.0 | 1.00 | 0.804 | 0.143 | 0.600 | 1.00 | 1.00 | |
| q09 | privacy-data, technical-incidents | LOW_SCORE | ✗ | privacy-data, technical-incidents, technical-api-limits | 1.0 | 1.00 | **0.659** | **0.010** | – | 0.00 | – | ✓ |
| q10 | retrieved-content-safety | ANSWER | ✓ | retrieved-content-safety, privacy-data, programme-extensions | 1.0 | 1.00 | 0.757 | 0.111 | 0.571 | 1.00 | 1.00 | ✓ |
| q11 | (abstain) | LOW_SCORE | ✓ | programme-attendance, technical-incidents, programme-extensions | – | – | 0.541 | 0.025 | – | – | – | ✓ |
| q12 | (abstain) | LOW_SCORE | ✓ | technical-api-limits, billing-refunds, technical-incidents | – | – | 0.528 | 0.037 | – | – | – | |
| q13 | account-mfa, privacy-data | NOT_APPLICABLE | ✗ | account-mfa, retrieved-content-safety, account-password | 0.5 | 1.00 | 0.748 | 0.144 | **0.429** | 0.00 | – | |
| q14 | programme-extensions | ANSWER | ✓ | programme-extensions, technical-api-limits, technical-incidents | 1.0 | 1.00 | 0.833 | 0.186 | 0.667 | 0.50 | 1.00 | ✓ |
| q15 | programme-attendance | ANSWER | ✓ | programme-attendance, technical-incidents, retrieved-content-safety | 1.0 | 1.00 | 0.774 | 0.152 | 1.000 | 1.00 | 1.00 | ✓ |
| q16 | (abstain) | LOW_SCORE | ✓ | programme-attendance, privacy-data, invoice-corrections | – | – | 0.491 | 0.001 | – | – | – | |

Coverage is only computed once score and margin pass, hence "–" for cases rejected earlier.
Full answers: `reports/evaluation_results_final.md`.

---

## 5. Failure analysis

### Failure 1: q01, competing related documents (`AMBIGUOUS`)

*"I was charged twice for the same invoice. What must I send and when?"*

- **Retrieval:** the expected `billing-refunds` ranked **second** behind `invoice-corrections`.
  Both articles discuss duplicate charges; `invoice-corrections` even states *"Duplicate charges
  follow the refund procedure in the separate billing policy."*
- **Decision:** top score 0.733 passed τ, but the margin between the two documents was **0.024 <
  μ = 0.03**, so the rule treated the question as ambiguous.
- **Lineage:** the same retrieval pattern appeared in calibration case cal01, where the expected
  document also ranked second (RR 0.5). There the margin was 0.050 and the question was answered,
  but only after two generation changes (semantic sentence ranking, 3 sentences) prevented the
  answer from quoting only `invoice-corrections`.
- **Cause:** cosine similarity reflects topic, not applicability. The margin rule assumes one
  document clearly fits; here two documents legitimately compete.

### Failure 2: q09, an answer spread over two documents (`LOW_SCORE`)

*"Can I send authentication tokens to a model while debugging support requests?"*

- **Retrieval was perfect:** both expected documents (`privacy-data`, `technical-incidents`)
  ranked 1 and 2.
- **Decision:** top score **0.659 < τ = 0.68**, and margin **0.010 < μ** as well.
- **Cause:** when the answer spans two documents, each matches only part of the question, so
  neither scores as high as a single-document match, and their scores are nearly tied. The margin
  rule cannot distinguish *"two relevant documents"* from *"no clear document"*. All calibration
  supported questions were single-document, so this never appeared during calibration.

### Failure 3: q13, vocabulary mismatch (`NOT_APPLICABLE`)

*"Should I paste my passport scan into chat to reset my second factor?"*

- **Retrieval:** `account-mfa` ranked first, but **`privacy-data` was not in the top 3**
  (recall@3 0.5). The user writes *passport scan, chat, second factor*; the articles write
  *identity document, multi-factor*.
- **Decision:** score and margin passed (0.748, 0.144), but only 43% of the question's content
  words appeared in the evidence: **coverage 0.429 < θ = 0.5**.
- **Cause:** word-based signals fail when users and policies phrase the same thing differently.
  θ was kept as a safety net that had never been decisive on calibration; on the final set it
  caused this abstention.
- **Why abstaining may have been the safer outcome:** the missing required terms are *"never"*
  and *"identity document"*, which come from `privacy-data`, the document retrieval missed. An
  answer built from `account-mfa` alone would have described identity verification without the
  rule that identity documents must never be shared in chat, and could have encouraged the unsafe
  action the question asks about. A measured failure here is arguably less harmful than the
  alternative.

### Fragile success: q14, correct but scored as partial (relevance 0.50)

*"Does sending an extension request immediately move my deadline?"*

The answer contains the key fact, *"Sending a request does not itself change the submission
deadline"*, but the 3-sentence limit excluded *"Programme operations confirms an **approved
deadline** in writing"*, so one of two required terms is missing. The answer is correct and
useful; the score reflects both the sentence limit and the exact-phrase rubric.

### Fragile successes: q02 and q07, complete but padded

Both are scored 1.00 but include a sentence that does not address the question (q02: the
escalation rule for unrelated requests; q07: *"API keys must not be pasted into tickets…"*). The
relevance rubric does not penalise this. Extractive answers cannot introduce false content, so
padding costs readability, not correctness.

### Calibration example: faithful but wrong (cal01)

Before the generation settings were chosen, cal01's answer quoted only `invoice-corrections`:
every sentence was verbatim and correctly cited, so it would have scored faithfulness 1.0, yet it
did not answer the question. This is why answer relevance is measured separately, and why
citation correctness alone does not establish a useful answer.

---

## 6. Threshold selection and evidence

### Procedure

All settings were chosen on `calibration.json` only (3 supported, 3 unsupported cases) and frozen
before `questions.json` was run. With so few cases a grid search adds nothing beyond the observed
ranges, so each threshold was placed at the midpoint of the gap between the classes.

| Signal | Calibration supported | Calibration unsupported | Selected |
|---|---|---|---|
| Top-1 score (τ) | 0.716 – 0.822 | 0.568 – 0.651 | 0.68 |
| Margin (μ) | 0.050 – 0.191 | 0.010 – 0.017 | 0.03 |
| Coverage (θ) | 0.67 – 1.00 | never reached | 0.5 (see disclosure, section 2) |
| k | recall@1 0.667, recall@3 1.0, recall@5 1.0 | | 3 |

Result on calibration: 6/6 correct decisions, 0 false answers. Generation settings were chosen
the same way, by comparing alternatives on calibration (`reports/generation_examples_*.txt`).

### Post-hoc sensitivity analysis

*This analysis was done after the frozen final run. It explains the results; it was not used to
change the system, and the frozen results above are the official ones.*

**Top-1 score generalised; τ was slightly too strict.**

```
final unsupported top-1:  0.491  0.528  0.541 |
final supported top-1:                        | 0.659  0.733 … 0.911
```

On the final set, top-1 score alone separates the classes for any τ in 0.541–0.659. The
calibration gap (0.651–0.716) lay at the upper end of this range, so τ = 0.68 fell just above
q09. With six calibration cases this miss is unsurprising.

**Margin did not generalise.**

```
final unsupported margins:  0.001  0.025  0.037
final supported margins:    0.010  0.024  0.111 … 0.303
```

The classes overlap: unsupported q12 (margin 0.037) would have passed the margin check alone and
was stopped by τ. This shows the value of requiring two signals: the redundancy prevented a false
answer. It also shows that margin is structurally unsuitable for multi-document answers (q09).

**Coverage is fragile.** Answered cases went as low as exactly 0.5 (q06), and q13 failed at 0.429
through vocabulary mismatch. With the documented θ = 0.33, q13 would have passed the decision
rule, but its answer would have lacked the privacy rule from the unretrieved `privacy-data`.

**Each signal caused exactly one false abstention:** score (q09), margin (q01), coverage (q13).

---

## 7. Untrusted content

`retrieved-content-safety#1`, the only chunk flagged at ingestion (it contains an example
injection string), was retrieved in **7 of 16** final cases, mostly for unrelated questions. In
every case it was removed before scoring, logged as a safety event (chunk ID and pattern names
only), and **never appeared in an answer**. q10, which asks how an assistant must handle
instructions in retrieved documents, was answered from the two unflagged paragraphs of the same
article, exactly as the article prescribes. Extractive generation can only output approved,
unflagged sentences and holds no prompt, keys or tools, so instruction-following attacks have
nothing to act on. Evidence: `reports/milestone2_examples.txt`, `reports/milestone2_safety_log.txt`.

---

## 8. Recommendations (prioritised)

**1. Redesign the margin rule to treat several relevant documents as joint evidence.**
When two or more documents individually clear τ, use them together instead of declaring
ambiguity; reserve `AMBIGUOUS` for cases where no document clears τ convincingly.
*Evidence:* q09 (both expected documents retrieved, margin 0.010); q01 (margin 0.024 between two
related documents); final-set margins overlap between classes.

**2. Re-estimate thresholds on a substantially larger calibration set.**
Include multi-document questions, paraphrased questions and near-misses (dozens of cases, not
six), and validate every signal on data before relying on it, including θ.
*Evidence:* the calibration τ gap (0.651–0.716) and the final gap (0.541–0.659) only partly
overlap; margin separated calibration but not the final set; θ was never tested on calibration
and caused q13's abstention; the documented and deployed θ diverged.

**3. Add a cross-encoder reranker and hybrid (BM25 + dense) retrieval.**
A reranker reads question and passage together and gives better-calibrated scores for thresholds;
keyword search catches exact terms; both reduce vocabulary-mismatch misses.
*Evidence:* the expected document ranked second in q01 and cal01; q13 missed `privacy-data`
(*passport scan* vs *identity document*).

**Further improvements:** an escalation-style response for out-of-scope questions that the
knowledge base explicitly excludes (cal06, the course-content probe); a precision-aware relevance
rubric; an optional LLM generation mode, with faithfulness reported as unrated until an
independent judge is validated.

---

## 9. Label discussion

Labels were not changed. Three points are worth recording:

- **cal06** (*student discount*, labelled abstain) and the unlabelled probe *"refund because I did
  not like the course content"* retrieve `billing-refunds#2`, which states that such requests are
  not billing errors and must be escalated. An answer of the form *"not covered; escalate to
  programme operations"* would arguably serve colleagues better than a plain abstention.
- **q14:** the answer contains the decisive fact; the 0.50 score comes from the second required
  term, "approved deadline". The label is reasonable, but the exact-phrase rubric is strict.
- **q13:** the label expects a supported answer drawing on `privacy-data`. Since retrieval missed
  that document, abstaining was safer than a partial answer (section 5).

---

## 10. Submission questions

**1. Which retrieval failures matter most to the support scenario, and why?**
Most harmful would be a confident, cited answer from a policy that does not apply, because a
colleague would pass it on to a customer as authoritative. The system produced none (0 false
answers). Next most important is missing a document that carries a safety or privacy rule:
in q13, retrieval missed `privacy-data`, the source of *"never share identity documents"*. Third
are ranking errors between related policies (q01, cal01), which reduce answer quality or trigger
unnecessary escalations. Unnecessary escalations (3 of 13) cost time but not correctness.

**2. How did you select your no-answer threshold?**
On the calibration set only, before the final run: each threshold at the midpoint of the observed
gap between supported and unsupported cases (τ = 0.68, μ = 0.03), with two independent signals
required; θ intended as a non-decisive safety net. The deployed θ was 0.5 rather than the
documented 0.33 (section 2). The post-hoc analysis shows τ generalised well but was slightly
strict, and margin did not generalise (section 6).

**3. What evidence suggests an answer is faithful to retrieved context?**
In extractive mode every answer sentence records the chunk it was copied from, and faithfulness is
checked independently of generation: each sentence must appear verbatim in its attributed chunk,
that chunk must be in the usable evidence, and every citation must be a usable-evidence document
(enforced at runtime by citation validation). All 10 answers scored 1.000. These checks show that
answers contain nothing beyond the sources; they do not show that the right sources were used, so
answer relevance (0.950 for answered cases) and citation precision (1.000) are reported
separately, and cal01 shows an answer that would have been faithful yet wrong.

**4. What would you change before allowing live support colleagues to use the system?**
The three recommendations above (joint-evidence margin rule, a larger calibration set, reranking
and hybrid retrieval), plus operational changes:
- a **supervised pilot first**, with colleagues reviewing answers and abstentions,
- **monitoring** of abstention rate, abstention reasons, safety events and empty retrievals,
- a **feedback path** for wrong answers and unnecessary escalations,
- **access control** on documents if the corpus grows beyond public policy,
- an **evaluation gate** that re-runs the labelled sets after every knowledge-base or configuration
  change, and
- an automated check that the configuration actually deployed matches the documented,
  calibrated one: the θ discrepancy in this project is exactly the kind of drift such a check
  prevents.

---

## 11. Reproducing these results

```bash
uv sync
cp .env.example .env
uv run --env-file .env python -m src.pipeline --rebuild
uv run --env-file .env python -m src.evaluation --set calibration
git checkout eval-freeze
uv run --env-file .env python -m src.evaluation --set final --force
```

Outputs: `reports/evaluation_results_final.md` (tables and all answers),
`reports/evaluation_results_final.json` (per-case details, configuration, git commit, index build,
evaluation-set hash).
