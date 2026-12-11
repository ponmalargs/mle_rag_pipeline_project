# Evaluation results: calibration

- Set: `data/evaluation/calibration.json` (sha256 `92a12f6d3e0fad29…`), 6 cases (3 supported, 3 unsupported)
- Code: commit `8d9d793c5fba9c9cd912561439637b9218209e8f` (uncommitted changes: True)
- Generation mode: extractive; embedding `BAAI/bge-small-en-v1.5` @ `5c38ec7c405e`
- Run at: 2026-12-11T10:59:29+00:00

## Metrics

| Metric | Value |
|---|---|
| recall@3 | 1.000 |
| MRR | 0.833 |
| Decision accuracy | 1.000 |
| Answer relevance (all supported) | 1.000 |
| Answer relevance (answered supported only) | 1.000 |
| Faithfulness (answered) | 1.000 |
| Citation precision (answered supported) | 0.833 |
| Cases with safety events | 0 |

## Decisions

| | Should answer | Should abstain |
|---|---:|---:|
| **Answered** | 3 | 0 (false answers) |
| **Abstained** | 0 (false abstentions) | 3 |

## Per-question results

| id | expected | decision | ok | top-3 documents | RR | relevance | missing terms | faithful | cited | safety |
|---|---|---|---|---|---:|---:|---|---:|---|---|
| cal01 | billing-refunds | ANSWER | ✓ | invoice-corrections, billing-refunds, privacy-data | 0.50 | 1.00 |  | 1.00 | invoice-corrections, billing-refunds |  |
| cal02 | account-mfa | ANSWER | ✓ | account-mfa, technical-incidents, account-password | 1.00 | 1.00 |  | 1.00 | account-mfa |  |
| cal03 | technical-api-limits | ANSWER | ✓ | technical-api-limits, billing-refunds, technical-incidents | 1.00 | 1.00 |  | 1.00 | technical-api-limits |  |
| cal04 | (abstain) | LOW_SCORE | ✓ | account-password, technical-incidents, billing-refunds | – | – |  | – |  |  |
| cal05 | (abstain) | LOW_SCORE | ✓ | invoice-corrections, billing-refunds, technical-api-limits | – | – |  | – |  |  |
| cal06 | (abstain) | LOW_SCORE | ✓ | billing-refunds, invoice-corrections, programme-attendance | – | – |  | – |  |  |

## Answers

**cal01**: Which payment details must I include when reporting a duplicate charge?

> Duplicate charges follow the refund procedure in the separate billing policy. [invoice-corrections] Northstar refunds duplicate payments when two captured transactions correspond to the same invoice. [billing-refunds] The requester must provide the invoice number and both payment references within 30 calendar days of the second charge. [billing-refunds]

**cal02**: Where should I open a ticket to replace a lost authenticator?

> When a phone is lost, replaced, or reset, support can reset multi-factor authentication only after identity verification. [account-mfa] The requester should open a support ticket from the registered email address and describe the lost-device situation. [account-mfa]

**cal03**: How should my integration handle rate limiting from the Northstar API?

> Northstar's project API accepts 60 requests per minute per API key. [technical-api-limits] A response with HTTP status `429` indicates that the limit has been reached. [technical-api-limits] Clients receiving `429` should wait and retry using exponential backoff. [technical-api-limits]

**cal04**: Can I extend my subscription for free because the platform was unavailable?

> I can't answer this from the approved Northstar knowledge base. No approved article is sufficiently related to this question. Please escalate the request or consult the responsible team.

**cal05**: What is the cancellation refund policy for an annual subscription?

> I can't answer this from the approved Northstar knowledge base. No approved article is sufficiently related to this question. Please escalate the request or consult the responsible team.

**cal06**: Is there a discounted subscription rate for students?

> I can't answer this from the approved Northstar knowledge base. No approved article is sufficiently related to this question. Please escalate the request or consult the responsible team.

