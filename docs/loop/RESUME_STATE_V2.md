# v2 Resume State

Inspection date: 2026-11-29.

## Git and gate state

- Branch: `Innovation-prototyping`, tracking `origin/Innovation-prototyping`; HEAD `ca491ec` (`docs(loop): add saved-results verification audit`).
- Last committed loop gate is v1: `loop-v1` and `loop-phase-11`. No `loop-v2*` tags exist. No v2 paths appear in path-scoped Git history.
- At resume, `tests/loop/test_scope_guard.py` was modified and these v2 paths were untracked: `configs/loop_v2.yaml`, `docs/loop/v2/`, `reports/loop/v2/`, `scripts/loop_v2_diagnose.py`, `scripts/loop_v2_family_search.py`, `src/xynapse/loop/v2/`, and `tests/loop/v2/`. Treat their prior contents as untrusted scratch until reviewed and gated; the diagnosis JSON is 1,251,840 bytes and must only be inspected structurally.
- `docs/loop/DIRECTION_DIAGNOSTIC.md` and `reports/loop/case_study_pten.json` are absent. This task records that fact only; it does not perform the follow-up work.

## Real-data roots

- The supplied data root `/Users/parthsrivastava/Developer/Xynapse-AI-` exists and contains `processed/labels_ddg.parquet` and `processed/labels_function.parquet`.
- Their SHA-256 values match the corresponding records in `docs/loop/DATA_INVENTORY.json`: `19c7dfe3c2ac0d608209e4ca5e9c70936dc448cd3cf724288f0d0748d84af65f` and `c09f6d98281b4ce585a9673e4f3884bcf8eb4db7968518ff135a94dd84392b`. No candidate search was required.
- The supplied family release directory `/Users/parthsrivastava/Downloads/TP63_TP73_RELEASE` exists. Its contents have not yet been inspected; F0 must read it as data and verify provenance before use.

## Resume point

No v2 phase had a committed gate at resume entry. V0 was incomplete at that point; the initial diagnosis artifacts were uncommitted scratch and were not trusted as completed work.

## V0 closure

- V0 source gate is committed as `dcfd301` (`loop-v2(phase-0): complete V0 baseline and H1 diagnosis`); push and tag status are recorded in the worklog after the gate operation.
- Baseline evidence is generated at `docs/loop/v2/BASELINE_V2.md` and `reports/loop/v2/baseline_v2.json`; the saved-v1 H1 diagnosis is at `docs/loop/v2/V2_DIAGNOSIS.md` and `reports/loop/v2/diagnosis_v2.json`.
- The family release directory was verified to exist but its contents remain unread; V1 precedes F0, where release contents will be inventoried read-only.

Predictions are computational hypotheses, not experimental findings.
