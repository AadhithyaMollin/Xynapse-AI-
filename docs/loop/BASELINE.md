# Phase 0 regression baseline

Baseline commands were run against the Phase 0 base commit with the Python 3.12 virtual environment. Raw outputs are in ignored `logs/loop_phase0_pytest.log`, `loop_phase0_validate_tables_verified.log`, `loop_phase0_leakage_audit.log`, `loop_phase0_claims_audit_verified.log`, and `loop_phase0_verify_all.log`.

- `PYTHONHASHSEED=0 timeout 3600 .venv/bin/python -m pytest -q -x --maxfail=5`: **PASS**. The complete pre-loop suite completed successfully; exact test count/runtime are preserved in the raw log.
- `timeout 300 .venv/bin/python scripts/validate_tables.py`: **FAIL / unavailable inputs**. It reports there are no parquet files in `data/processed/`; the directory does not exist in this checkout.
- `timeout 300 .venv/bin/python scripts/leakage_audit.py`: **FAIL / unavailable inputs**. It raises `FileNotFoundError` for `data/interim/split_assignments.parquet`.
- `timeout 300 .venv/bin/python scripts/claims_audit.py`: **FAIL / existing text mismatch**. `app/app.py` does not contain the audit's exact required disclaimer, though its current disclaimer includes the computational-prediction caveat and further clinical-diagnosis language. The app is protected except for a minimal loop hook; do not alter existing disclaimer behavior to hide this baseline.
- `timeout 300 .venv/bin/python scripts/verify_all.py`: **FAIL / expected absent full-data and sibling-clone prerequisites**. It reports missing processed predictions/splits, frozen model artifact files not present in this checkout, the claims-audit mismatch, and absent sibling clone `/Users/parthsrivastava/Developer/xynapse-shared`; the dashboard AppTest subcheck passes. Exact check-by-check output is in the raw log.

These failures are recorded as the comparison baseline, not fixed by changing protected files. A Lab Loop gate passes only if all new tests pass and existing outcomes are no worse than these observed results. The `DEMO - NOT REAL` prediction table was not used for baseline tests or loop evaluation. `verify_all.py` rewrites `reports/gates/phase_13_verify_all.txt`; that out-of-scope side effect was restored immediately and no such path is included in this branch.

Predictions are computational hypotheses, not experimental findings.
