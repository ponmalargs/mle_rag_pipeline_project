# Calibration baseline (no threshold)

Cases: 6 (3 supported, 3 should abstain)

| Metric | Value |
|---|---|
| recall@1 | 0.667 |
| recall@3 | 1.0 |
| recall@5 | 1.0 |
| MRR | 0.833 |
| Top-1 score, supported | {'n': 3, 'min': 0.716, 'median': 0.756, 'max': 0.822} |
| Top-1 score, should abstain | {'n': 3, 'min': 0.568, 'median': 0.601, 'max': 0.65} |
| Abstain cases scoring >= lowest supported | 0 |

| id | abstain? | expected | top-1 doc (chunk) | top-1 | margin | expected score | RR |
|---|---|---|---|---:|---:|---:|---:|
| cal03 | False | technical-api-limits | technical-api-limits (technical-api-limits#0) | 0.822 | 0.191 | 0.822 | 1.00 |
| cal01 | False | billing-refunds | invoice-corrections (invoice-corrections#1) | 0.756 | 0.050 | 0.705 | 0.50 |
| cal02 | False | account-mfa | account-mfa (account-mfa#0) | 0.716 | 0.121 | 0.716 | 1.00 |
| cal05 | True | - | invoice-corrections (invoice-corrections#1) | 0.650 | 0.017 | 0.000 |  |
| cal04 | True | - | account-password (account-password#1) | 0.601 | 0.010 | 0.000 |  |
| cal06 | True | - | billing-refunds (billing-refunds#2) | 0.568 | 0.014 | 0.000 |  |
