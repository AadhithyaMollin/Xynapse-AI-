# Lab Loop unknowns and fallbacks

## Phase 0 observations

- Real processed predictions, Tier-1 feature tables, labels, split assignments, and local source datasets are absent. Fallback: Tier C; implement and test on generated synthetic fixtures only; include a human-run real-data kit where scope permits.
- The exact physical schema of a real `features_tier1.parquet` and the prediction/feature join from a pipeline output could not be inspected because those files are absent. The declared feature contract was read from `src/xynapse/schema.py`, `src/xynapse/features.py`, and frozen model metadata. Fallback: validate schemas at load time and fail with the missing path/column details.
- The short HEAD request to the exact documented ProteinGym page timed out; availability of future data-card-approved downloads is unknown. Fallback: do not fetch labels or construct alternate URLs here; remain Tier C.
- Remote push permissions are unknown. `origin` is configured, but no push was attempted during orientation. Fallback: attempt push at a phase gate; if it fails, preserve local commits and record exact output in `PUSH_STATUS.md`.
- ESM cache entry points to a 35M model snapshot; whether the pipeline can load it with this installed Transformers version is not required for synthetic Lab Loop work and has not been smoke-tested.
- `scripts/verify_all.py` requires local data, frozen binaries, and a sibling clone layout not present here. Its baseline failures are captured in `BASELINE.md`; do not fabricate a passing result.

## Deferred checks

- Whether the eventual full benchmark has enough non-training real assays for a meaningful statistical comparison remains unknown until data are available. Fallback: Tier-C report only; no real headline claim.
- GitHub origin acceptance, permissions, and remote tag policy remain unknown until the first allowed phase-gate push.

Predictions are computational hypotheses, not experimental findings.
