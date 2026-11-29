# Lab Loop decisions

## Phase 0

- **Branch name:** Use `Innovation-prototyping`. The requested literal `Innovation prototyping` is rejected by Git because branch refs cannot contain spaces. `feat/lab-loop` was rejected because the user's opening instruction explicitly names the new branch; the valid hyphenated form preserves that intent. The branch was created from the verified `main` tip recorded in `BASE_SHA.txt`.
- **Git convention conflict:** `AGENT_BRIEF.md` says never to run Git commands, but the Lab Loop contract explicitly requires a branch, base SHA, scope guard, commits, tags, and pushes. The newer task-specific R4 and scope rules are required to implement the requested work; the older blanket prohibition is not applied to this task.
- **Baseline failures:** Do not alter protected project files to fix missing local data or the existing claims-audit disclaimer mismatch. Record these as baseline conditions and keep the loop scope guard active.
- **Benchmark tier:** Select Tier C. No source labels or local processed feature/prediction pool is available in this checkout, and the one short-timeout network HEAD probe timed out. Cached ESM files do not make the DMS labels available. Do not use the tracked `DEMO - NOT REAL` parquet for benchmarking.
- **Dependency install:** Use the documented Python 3.12 interpreter and install the project requirements constrained by the checked-in lock. No new dependency is justified for Phase 0.

## Phase 2

- Candidate files are pipeline predictions and adjacent Tier-1 features; this loader accepts a directory or either parquet path, requires both inputs, and validates complete mutation tables. Partial scored/oracle intersections belong in the simulator, not in source-table validation. This rejects silently accepting a truncated pipeline artifact.
- If predictions duplicate a numeric Tier-1 feature column, verify it against the feature table and then use the feature-table copy. This avoids pandas suffix ambiguity and rejects inconsistent copies instead of silently choosing one.
- Replicates are averaged only within the same mutation key and (when present) the same `assay_id`; distinct assay IDs remain separate measurements. Averaging values across different assays was rejected because assay direction and scale are not interchangeable.
- Invalid observation rows are returned in a row-level error report; missing file/header/schema errors raise typed exceptions. A zero-byte CSV is an error, while a header-only CSV is a valid empty upload.

## Phase 3

- Direction uncertainty uses a paired, nonparametric percentile bootstrap at the 2.5th and 97.5th percentiles with an explicit NumPy seed. BCa intervals were rejected for this small-n adapter because the more elaborate jackknife correction adds instability without a preregistered requirement. Resamples with undefined Spearman correlation are omitted; if none remain, the state is ambiguous and the interval is absent.
- An all-NaN numeric candidate column is imputed to zero before pool standardization and is explicitly listed in feature metadata; its standardized values are zero. A constant column uses scale one. Dropping such columns was rejected to keep the fitted feature inventory stable and observable.
- The intercept is the measured-label mean and is treated as a fixed unpenalized estimate; posterior covariance covers only the standardized slope features. This follows the specified centered-label formulation rather than adding an unrequested intercept prior.
- Marginal-likelihood restarts are fixed and deterministic; the configured default hyperparameters remain a candidate solution, so optimization cannot return a lower objective merely because a restart found a worse local optimum.

## Phase 4

- Fit the single interval scale from the pooled dev-prediction quantile of absolute standardized residuals, divided by the nominal normal quantile. Per-assay scaling was rejected because this phase registers one scalar and needs a defined aggregation rule; the report must still retain assay-level results.
- Calibration input explicitly carries `split` and rejects any non-dev row. A caller cannot pass a mixed dev/test table and accidentally leak held-out coverage into the fitted scale.
- Empty coverage data and non-positive predictive variances are errors rather than NaN or silent exclusions, so downstream JSON cannot accidentally serialize an undefined metric.

## Phase 5

- Acquisition consumes already pool-standardized feature-design columns; callers may pass the design matrix separately when their keyed table retains raw pipeline columns. Silent re-standardization inside acquisition was rejected because it could refit statistics on a subset after labels arrive.
- Cold-start medoid selection uses squared Euclidean distance, whose exact medoid is the candidate nearest the pool centroid. This preserves the medoid definition in that metric without constructing a quadratic candidate-by-candidate distance matrix. Uncovered positions are preferred until each feasible position has representation.
- Greedy selection completes exploit picks before explore picks, updating the posterior covariance after every pick. A different interleaving was rejected because it adds an unregistered policy choice and complicates reason-count guarantees.
- If the per-position cap makes the requested batch infeasible, acquisition raises a typed error rather than silently returning a short batch or violating the cap. The output key is the mutation token, accompanied by all key fields so CSV exports remain unambiguous.
- The naive zero-shot baseline assumes a positive anchor-to-assay relation; the oracle-sign baseline receives only a precomputed sign from the simulator, never oracle labels or values.

## Phase 6

- Synthetic generator parameters and quick/full assay counts live in the strict loop config. Generated Tier-C features are explicit synthetic proxies, not Tier-1 model outputs; benchmark artifacts state this in both `data_origin` and a visible banner.
- Simulation evaluation keeps a separate truth mapping for scoring. Strategy calls receive only the scored/oracle intersection, feature matrix, queried-key history, and the oracle sign only for the intentionally favorable oracle-sign baseline. An injected oracle can be checked with a poisoned attribute guard.
- Evidence fitting uses the dual posterior/determinant form for wide low-N designs and primal solves for tall designs. The log-space bounds exclude numerically extreme variance/precision combinations; default prior settings remain candidates in optimization.
- Primary EF uses a top set of `ceil(q * intersection_size)` candidates, stable-key ties, and the registered denominator `q`; the pool intersection is computed before the top set. Across-assay comparisons are descriptive below the preregistered assay-count threshold; Wilcoxon is limited to primary EF when eligible.
- Benchmark JSON omits timestamps and records the config hash, source-tree hash, git SHA, and source-dirty flag. Repeated runs with the same committed source/config/seeds are expected to be byte-identical.

## R0 real-data resume

- **Gate outcome:** Pass at demo-grade because the supplied PTEN scored pool and its recorded real assay labels have exact key overlap and the frozen membership evidence is readable. Do not call the present inventory claim-grade: held-out features and labels intersect, but their frozen-model predictions are not in the supplied predictions table yet.
- **Case-study assay handling:** retain every assay listed in `reports/tables/case_study_assays.csv` as a separate dataset; do not select or discard assays based on observed performance. Use PTEN as the demo gate path because its recorded assay keys match the scored pool without a WT-key conflict.
- **Observed TP53 mismatch:** do not coerce the nineteen R72 label keys in the three full Giacomelli assays to the pool WT. Preserve these as validation errors/unmatched rows; the Kotler assay keys match.
- **Column discrepancy:** when the case-study reference's raw mutant-column value differs from the actual archive CSV schema, parse only the inspected archive field `mutant` and report the mismatch. Trusting the reference field without checking the file was rejected.
- **Provenance:** because no `pipeline_summary.json` accompanied the supplied processed tables, real pool loading must require an equivalent verifiable provenance record bound to the exact pool hash and frozen model manifest. Missing provenance must fail loudly.
- **Data safety:** use the externally supplied data root read-only; keep both it and the untracked workspace `processed/` data out of Git staging. Do not remove the prior synthetic reports until the real-data gate is documented as passed.

## Real-data-only resume decisions

- **R0 gate:** The supplied, checksum-verified PTEN scored pools and assay labels satisfy demo-grade real-data availability. This supersedes the Phase 0 Tier-C assessment, which was based on the checkout state before the external processed data directory was supplied. Held-out real labels and features are present, but held-out frozen predictions remain missing; therefore the inventory is not claim-grade yet.
- **Synthetic path removal:** Synthetic generator code is test-only under `tests/loop/`. The product benchmark accepts only verified real pools and labels, and requires a commit containing `docs/loop/PREREG.md` before it can evaluate an assay. Generated synthetic reports were removed after the real-data gate passed; no synthetic output is retained in `reports/` or user-facing material.
- **Untracked processed mirror:** The root-level `processed/` directory is a byte-identical duplicate of the supplied processed inputs. Preserve the data in place and exclude only that local path using `.git/info/exclude`; do not add it to the repository or modify the files.
- **Assay label extraction:** For ProteinGym case-study entries, use only the archive member, mutant field, and assay checksum recorded in `DATA_INVENTORY.json`; hash-check both archive and decompressed member before parsing `DMS_score`. For the processed held-out tables, select the configured protein and assay/source key and use `score_norm` for function or `ddg` for stability. Do not infer or coerce mismatched mutation keys.
- **Preregistration enforcement:** The runner requires a machine-readable JSON block in `PREREG.md`, a matching protein/target/assay/split/objective assignment, and the split commit SHA recorded in the current committed document. The plan and its SHA must be committed in separate steps because a commit cannot contain its own final SHA; any assignment drift between those commits blocks evaluation.
- **Training membership evidence:** The frozen function/stability model metadata provides `n_proteins` but does not enumerate IDs. Use the checksum-verified processed label tables' `split_id=train` rows to reconstruct the exact protein and cluster membership, cross-check the distinct training-protein count against the frozen model metadata, and assert both protein- and cluster-level disjointness. Do not infer member IDs from model counts.
- **Frozen inference bundle:** Use the exact frozen model bundle archive listed in `reports/model_artifact_bundle.json` for temporary prediction inference. Do not use the similarly named function logistic calibrator from the team-handoff package; its role and checksum differ from the frozen auxiliary logistic comparison model.

The Phase 0 Tier-C and Phase 6 synthetic-runner decisions above are retained as historical records and superseded by this real-data-only resume.

## Phase 7 implementation decisions

- Tune `ucb_beta`, `explore_frac`, and `max_per_position` separately for function and stability. Pooling targets was rejected because their measured scales and assay semantics differ; each target's objective remains the pre-registered assay-value direction.
- Select by the unweighted mean of per-assay adaptive-full EF@B over `as_is` dev episodes. Exact score ties prefer registered defaults, then the closest defaults, then stable numeric order. This prevents the larger assays from dominating the target-level tuning objective.
- Require the frozen parameter JSON to be a committed, byte-identical `REAL` artifact before any test-split benchmark call. The test runner refuses to overwrite existing test outputs; test results are written only after every preregistered test assay completes.
- Fit variance inflation on the selected adaptive-full policy's dev-only unqueried predictions, and use that frozen scalar for test interval coverage. This is not split-conformal calibration; acquisition changes the queried/unqueried distribution, so coverage remains an empirical report rather than a guarantee.
- Report aggregate metrics separately by target. Do not combine function and stability assays for cross-assay inference. The available test-assay counts do not satisfy the six-assay threshold for Wilcoxon; wins/ties/losses remain descriptive.
- The supplied generated pools are verified against their prediction/feature hashes, frozen manifest, and frozen bundle checksums. Existing sidecars do not encode historical library versions; runtime parity evidence and the limitation are recorded in `ENV.md`. Do not rewrite external source data to add retrospective metadata.
- The full dev grid is parallelized by independent `(parameter setting, dev assay)` blocks. Workers are capped at logical CPU count minus two, BLAS/OpenMP thread pools are limited to one thread per process, and each completed block is atomically checkpointed with config, seed, dataset-ID, and checksum validation. The registered grid, seed list, objective, and dev/test assignments are unchanged.
- Standardized absolute residuals—not raw measured values—are stored in compressed per-assay dev calibration checkpoints. This preserves exact pooled-quantile calibration while keeping checkpoints resumable and avoiding raw-label duplication in reports.
- Before the full run, serial and process-pool block JSON were compared byte-for-byte on a small test-fixture subset and a small real dev subset; both matched. These parity checks wrote no benchmark artifacts.

Predictions are computational hypotheses, not experimental findings.

## Lab Loop v2 resume decisions

- **V0 diagnosis provenance:** Keep verified feature/label input hashes in `dataset_checksums`; keep the v1 aggregate and derived episode-manifest hashes in a distinct `source_artifact_checksums` field. This preserves the source chain while remaining compatible with the legacy audit's dataset-inventory contract. Rejected: classifying report/manifest hashes as dataset checksums or weakening the existing audit.
- **Family release discovery:** Use the human-supplied `/Users/parthsrivastava/Downloads/TP63_TP73_RELEASE` because it exists. The uncommitted `family_search_v2.json` / `NEED_FAMILY_RELEASE.md` scratch says `not_found` and is inconsistent with that verified input; it will be discarded and F0 will inventory the supplied directory read-only. Rejected: selecting another search hit or treating the stale missing-release note as authority.
- **Scope guard protected files:** Apply v1-protection checks to working-tree changes relative to `HEAD`, while retaining the older base-to-HEAD allowlist check for historical v1 changes. This catches unauthorized edits without retroactively blocking the completed v1 history. Protect `LOOP_REPORT.md` by default; V7 may add only a byte-identity-verified generated-report exception. Rejected: relying on the broad historical path prefix alone or broadly permitting all v1 modules/results.
- **V1 function label source:** Use the actual `source` column (`proteingym`) for function assay provenance and require exactly one source per assay; do not substitute `assay_id`. The stability table has no `assay_id`, so validate its source at the existing protein-level assay unit. Rejected: guessing a source from identifiers or weakening consistency checks.
- **V1 OOF anchors:** Recognize `ddg_pred` and `p_impact` as prediction columns during candidate discovery, but accept no OOF anchor because available files lack row-level predictions with documented cluster-grouped folds. Track L therefore remains `esm_llr` only. Rejected: treating a `cv_fold` column or aggregate OOF metrics as proof of row-level OOF predictions.
- **F0 release provenance and quarantine:** The supplied release has no source-authenticating README, manifest, checksum list, or data card. Its TP63/TP73 sequence and pool files remain `unverified-by-source` even where schema, pool geometry, and WT consistency checks pass; they are excluded from result JSONs and claims under R19. Rejected: treating computed hashes or structural completeness as source provenance.
- **F0 family tiers:** TP63 and TP73 are LT-C for verified evaluation because no source-documented assay-grade labels were found and the positional annotations do not establish a damaging class. TP53 remains an exploratory/source-only member because v1 already saw its case-study labels; PTEN is only the negative control, not a family member. Rejected: promoting annotations or previously seen TP53 results into fresh family evaluation.
- **F0 identity and scoring evidence:** Compute and retain every TP53-to-training-sequence alignment in the leakage artifact, but do not align quarantined TP63/TP73 candidate sequences for leakage claims. Record the scoring-context limit and overlength behavior only after the scorer source hash matches the verified V1 inventory; its implementation rejects overlength inputs rather than silently truncating. Rejected: using unverified release sequence files for identity claims or relying on a recollected pipeline limit.
- **F0 provenance field separation:** Keep verified source-data checksums in `dataset_checksums`, and place generated inventory, case-study CSV, and report hashes in `source_artifact_checksums`. This matches the v1 audit contract while preserving traceability and prevents unverified release assets from being represented as result datasets. Rejected: weakening provenance tests or labeling generated artifacts as source datasets.
