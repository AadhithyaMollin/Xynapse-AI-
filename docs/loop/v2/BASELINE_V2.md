# V0 Baseline and Diagnosis

Branch `Innovation-prototyping` at HEAD `ca491ec82a898a5ca81b36ef68f21ddfd81c0cb5`. Inputs are real; held-out diagnosis is exploratory because the v1 assays have already been seen.

## Regression and audit baseline

| Check | Status | Details |
|---|---|---|
| Full regression suite | PASS | 271 passed, 0 failed, 0 skipped in 38.68s |
| Scope guard + v2 config tests | PASS | 12 passed, 0 failed in 0.08s |
| `validate_tables` | FAIL | [FAIL] features_tier1.parquet; [FAIL] labels_ddg.parquet; [FAIL] labels_function.parquet |
| `leakage_audit` | FAIL | FileNotFoundError: [Errno 2] No such file or directory: '/Users/parthsrivastava/Developer/Xynapse-AI-/data/interim/split_assignments.parquet' |
| `legacy_claims_audit` | FAIL | FAIL: app/app.py contains the required disclaimer | disclaimer_present=False |
| `loop_claims_audit` | PASS | verified |

`validate_tables` was run against the supplied processed directory. The pre-existing data-table/proteins membership mismatch and missing checkout-local split table are recorded, not repaired in this scope. The legacy claims audit's remaining protected-file disclaimer mismatch is in `app/app.py`; all v2-authored docs pass its disclaimer checks. `loop_claims_audit.py` passes.

## Saved v1 episode diagnosis (exploratory)

H1 verdict: **H1 supported**. The script checked 720 saved episodes across 4 stability assays; it did not rerun v1 evaluation.

| Quantity | Value |
|---|---:|
| adaptive_full first-block hit rate | 0.145833 |
| adaptive_full later-block hit rate | 0.595833 |
| Oracle-sign EF gap reduction attributed to round zero | 1.229167 |

The detailed per-assay diagnosis is in `V2_DIAGNOSIS.md`; the source JSON records the real dataset checksums and saved-episode manifest.

Predictions are computational hypotheses, not experimental findings.
