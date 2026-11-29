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
- **Result:** The full parallel run has not yet been restarted. No partial report or freeze artifact was present when this change was made; the earlier worker was terminated before implementation. The next action is the full preregistered dev run, which will resume from valid block checkpoints if interrupted.

Predictions are computational hypotheses, not experimental findings.
