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

## R0 real-data resume updates

The earlier missing-data and Tier-C entries describe the checkout before the supplied external data root and are superseded by `RESUME_STATE.md`, `DATA_INVENTORY.md`, and `ENV_TIER.md`.

- Real case-study predictions, Tier-1 features, ProteinGym labels, held-out Tier-1 features, and held-out label tables were verified in the supplied data root. Held-out frozen predictions are still absent until the preregistered Phase 7 materialization step.
- The frozen model metadata JSONs contain cohort counts but do not list member IDs. Exact train/test proteins and clusters were reconstructed from checksum-verified label-table `split_id` values and cross-checked against the frozen `n_proteins` values; this source distinction is recorded in `DATA_INVENTORY.json`.
- The exact frozen inference archive is available and verified. The team-handoff `function_logistic_tier1.joblib` has a different role and checksum from the auxiliary frozen logistic comparison model; it must not be substituted during inference.
- Network and push access were verified during R0 and the Phase 6-real branch/tag push succeeded; see `NETWORK_PROBES.json` and Git history. The old corresponding unknowns are closed.

Predictions are computational hypotheses, not experimental findings.
