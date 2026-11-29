# Lab Loop blockers and resolved attempts

## Phase 0 scope-guard attempt

- **Symptom:** The first scope-guard run rejected the untracked `docs/loop/` and `tests/loop/` directory paths and also correctly detected a change outside the allowlist at `reports/gates/phase_13_verify_all.txt`.
- **Hypothesis:** Git's default porcelain status reports untracked directories with a trailing slash, while the guard normalized that slash before checking the allowed directory prefixes. Separately, the existing `scripts/verify_all.py` rewrites its checked-in gate report as a side effect.
- **Change:** The guard now explicitly allows the normalized roots of allowlisted directories. The verifier-generated report modification was restored because the working tree was clean before the verifier ran. The baseline records that the verifier should not be rerun casually.
- **Result:** The focused scope-guard test passed after the change, and the full test suite passed with the guard included. No report file is changed in the current worktree.

## Phase 1 config test attempt

- **Symptom:** The first focused config test run reported a failed message match for an invalid `explore_frac` value.
- **Hypothesis:** The error message was correct; the test's regular expression treated the square brackets in `[0, 1]` as a character class.
- **Change:** Escape expected literal error-message text with `re.escape` and re-run the focused tests.
- **Result:** All focused loop tests passed; no validation rule or tolerance was weakened.

## Phase 2 data-layer attempts

- **Symptom:** The first IO test collection found invalid Python syntax in the non-finite-value mask.
- **Hypothesis:** A boolean negation was written directly after a bitwise operator.
- **Change:** Parenthesize the scalar boolean before combining it with the NumPy mask.
- **Result:** Test collection proceeded; no validation rule changed.

- **Symptom:** Follow-up IO tests showed that a missing directory was reported as an invalid parquet path and a key-mismatch fixture failed earlier on a duplicate.
- **Hypothesis:** A nonexistent directory has no `is_dir()` signal, and changing one alternative residue in a complete table necessarily duplicates a key.
- **Change:** Resolve non-parquet inputs as output directories and build a valid complete pool with a different WT/key set for the mismatch case.
- **Result:** The intended actionable missing-file and key-join checks were reached and passed.

- **Symptom:** A repeated observation with a blank optional `assay_id` was averaged, but its duplicate warning was absent.
- **Hypothesis:** Pandas group-key null normalization no longer matched the row-number lookup key used to emit warnings.
- **Change:** Group validated Python records deterministically using explicit tuple keys, preserving `None` for an absent assay id.
- **Result:** The blank-id replicate test now verifies both the average and warning; the focused parser and IO suite passes.

## Phase 3 focused-test assumptions

- **Symptom:** The first adapter/feature/direction test run failed two assertions: a zero-valued prior feature was expected to have positive epistemic variance, and a pool-median-imputed standardized value was expected to equal zero.
- **Hypothesis:** Both test expectations ignored the model's defined geometry: a zero design row has exactly zero epistemic variance, and median imputation followed by mean-centering is not generally zero.
- **Change:** Assert zero epistemic variance for the zero query row and positive variance for a nonzero row; calculate the imputed standardized value from the measured finite pool median and fitted pool mean/scale.
- **Result:** These were specification-consistent assertion/fixture corrections, not relaxed numerical tolerances. The final focused rerun passed all 21 model, feature, and direction tests.

## Phase 5 spread-test fixture

- **Symptom:** The initial spread assertion failed: after two selections, the two-dimensional circular feature pool exhausted its independent directions and stable tie-breaking chose neighboring points.
- **Hypothesis:** This was a fixture geometry limitation, not a covariance-update or selection defect; posterior uncertainty was tied for the remaining points after the feature rank was exhausted.
- **Change:** Use duplicated orthogonal feature clusters, so selecting one cluster removes uncertainty for its duplicate while independent clusters remain available. Keep the required comparison against a fixed seeded random batch.
- **Result:** The greedy selections stay separated and the acquisition focused suite passes. The selector itself was not changed to add an unregistered distance heuristic.

## Phase 6 posterior conditioning

- **Symptom:** The first quick synthetic benchmark emitted repeated large-jitter warnings during evidence optimization on low-N, high-dimensional designs.
- **Hypothesis:** Forming a feature-space Gram determinant and solving the primal posterior at extreme optimizer probes was numerically ill-conditioned when the design was rank deficient. Relative jitter at those probes could distort the marginal likelihood.
- **Change:** Evaluate posterior and determinant systems in the smaller dual space when labels are fewer than features, use the primal form for tall designs, and bound evidence-fit precisions/noise away from numerically extreme lower values. Keep bounded Cholesky escalation and its warning behavior intact.
- **Result:** Fixed-hyperparameter posterior tests and the synthetic episode suite pass; the quick benchmark rerun completes with no Cholesky stabilization warnings and byte-identical aggregated JSON across repeated runs.

## Phase 7 dev-grid runtime

- **Symptom:** The full serial dev-grid attempt exceeded practical wall time without writing a complete tuning artifact or parameter freeze. The output code wrote artifacts only after all grid and calibration evaluations completed.
- **Hypothesis:** Each `(setting, assay, seed)` episode performs repeated evidence-optimized Bayesian fits over all rounds. The measured single-episode runtime made the total serial full grid too expensive to wait for without durable progress.
- **Change:** Replace serial execution with independent process-pool blocks, reserve two logical CPUs, cap numerical-library threads at one per worker, and atomically checkpoint each setting/assay and calibration/assay block. Resume validates the exact preregistered seeds, config hash, dataset IDs, data checksums, and selected calibration setting before reusing a checkpoint. A small fixture and real-dev subset passed byte-for-byte serial/parallel parity before the full run.
- **Result:** The full parallel dev run completed; all grid and calibration blocks were checkpointed, validated, and used to write `reports/loop/dev_tuning.json` and `reports/loop/frozen_loop_params.json`. The prior serial attempt produced no checkpoint/final artifact. At the end of this dev tuning operation, the test split had not yet been evaluated.

## Phase 7 checkpoint provenance wrapper

- **Symptom:** The directory-wide real-output audit found that new per-episode checkpoint JSONs carried provenance only inside the nested `checkpoint` object, while the product contract and test require top-level `data_origin`, `dataset_ids`, and `dataset_checksums` on every report JSON.
- **Hypothesis:** The checkpoint envelope was task-verifiable but did not meet the uniform top-level provenance schema used by reports and downstream audits.
- **Change:** Add the three top-level provenance fields to newly produced checkpoint JSON and validate them against the nested checkpoint metadata. Migrate the already-computed real checkpoint wrappers by copying only those fields from the recorded metadata; verify each embedded episode's canonical digest is unchanged.
- **Result:** The checkpoint payload digests remained identical through the wrapper migration, and the focused provenance audit plus full test suite passed. No held-out episode or metric was recomputed.

## Phase 7 real-data causality probe

- **Symptom:** An initial direct-oracle probe diverged in later rounds after permuting labels for all unqueried candidates.
- **Hypothesis:** That probe also changed the measurements returned when a subsequently selected candidate was queried, so its later history legitimately differed; it was not the registered metamorphic test, which preserves the labels of queried keys and mutates only labels that remain unqueried.
- **Change:** Re-run the real-data check following the test contract: restore each selected key's original measurement before appending it to history, then permute values only among still-unqueried keys.
- **Result:** All proposed batches matched across the real dev assay for the full configured episode; details are in the ignored `logs/loop_phase7_real_dev_causality.log`. No test-split data were used by this causality probe.

Predictions are computational hypotheses, not experimental findings.

## Phase 9 state and multipage regression

- **Symptom:** The first complete Phase 9 regression run had 249 passing tests and one failure: rejecting a bad-wild-type ingest had still rewritten the session file because `_load_session()` persisted relocated-path metadata during a read. The existing dashboard test also requires exactly its original five tabs; adding Lab Loop as a sixth tab violated that contract. The scope guard additionally saw the newly created `app/pages/` as a directory-level untracked path.
- **Hypothesis:** State hydration and persistence were coupled even for rejected operations; dashboard integration should use Streamlit's separate multipage navigation rather than changing the existing tab set. Git's default porcelain collapses new directories unless untracked files are expanded.
- **Change:** Make `_load_session()` read-only and persist refreshed paths only when a successful state-changing operation saves state; test that rejected ingest and status leave bytes unchanged and a successful proposal persists rebasing. Register Lab Loop in `app/pages/2_lab_loop.py`, leaving the original five tabs intact. Ask the scope guard for `--untracked-files=all` so each new file is validated against the allowlist.
- **Result:** Focused state/UI/scope/dashboard tests passed (20 passed); full suite passed (250 passed). Real-data AppTest using `XYNAPSE_DATA_ROOT=/Users/parthsrivastava/Developer/xynapse-ai/data` rendered the provenance-verified PTEN pool and checksum-verified `PTEN_HUMAN_Matreyek_2021` assay with no exceptions or errors. Existing claims-audit mismatch in protected `app/app.py` and missing checked-out tables remain the recorded baseline.
