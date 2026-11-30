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

## Phase 10 frozen-split validation

- **Symptom:** The first report-rendering test rejected the committed frozen-parameter artifact because the renderer expected `split: "dev_selection_frozen_test_once"`.
- **Hypothesis:** The renderer inferred the wrong split label. The registered protocol selects and freezes parameters on `dev`, then the aggregate reports the one-time `test` evaluation; both artifacts cite the same preregistration commit.
- **Change:** Validate the aggregate as `test`, the frozen parameter artifact as `dev`, and require the preregistration commit to match between them. Do not alter or rerun any held-out episode.
- **Result:** The validation correction matches the verified JSON artifacts; rerun the focused report tests before considering Phase 10 complete.
- **Symptom:** The next report test reached calibration rendering and raised `KeyError: 'dev_interval_coverage_before'`.
- **Hypothesis:** The renderer used an abbreviated key not present in the frozen dev artifact; the saved schema uses `dev_interval_coverage_before_inflation` and `dev_interval_coverage_after_inflation`.
- **Change:** Read the exact recorded keys; no calibration or test result is recomputed.
- **Result:** Re-run the report tests and complete report generation before closing this blocker.
- **Symptom:** The first claims-audit test rejected an existing number from the legacy README before reaching the new Lab Loop content.
- **Hypothesis:** The audit applied its JSON-only numeric rule to the entire README, including protected pre-existing text, rather than only the generated LOOP block.
- **Change:** Keep exact full-README regeneration validation, but inspect numeric literals only in the generated LOOP block and LOOP_REPORT as specified.
- **Result:** Re-run the audit and its tampered-number test; no legacy README text or registered evaluation data is modified.
- **Symptom:** The narrowed numeric audit then rejected a displayed held-out coverage mean that is not stored as a single scalar in one episode.
- **Hypothesis:** The renderer correctly computes a mean across the saved episode JSON, but the audit's initial source-value set included only individual values and direct percentages.
- **Change:** Add the exact JSON-derived secondary means produced by the report renderer to the allowed source values; keep rejecting literals not derivable from these inputs.
- **Result:** Re-run focused audit tests, including the temporary tampered-number test.
- **Symptom:** A stricter provenance consistency check rejected the frozen dev artifact because its dataset IDs and checksums differ from the held-out test aggregate.
- **Hypothesis:** Those artifacts intentionally describe disjoint cohorts: dev inputs freeze the adapter/calibration settings, while the aggregate records test inputs. Requiring identical dataset provenance would erase the split boundary.
- **Change:** Validate shared config/seed/preregistration metadata, assert dev/test dataset IDs are disjoint, and report the two provenance inventories separately.
- **Result:** Re-run focused tests and regenerate the report from the existing artifacts; do not recompute any dev or test episode.
- **Symptom:** Episode-level provenance validation rejected a test episode because its `dataset_ids` contains only its own assay and its checksum keys are assay-local, while the aggregate stores the full held-out inventory with assay-prefixed checksum keys.
- **Hypothesis:** Per-episode provenance is intentionally scoped to that assay; equality with the aggregate-level inventory is too strict.
- **Change:** Require each episode to name exactly its own assay and compare its local checksum map to the matching assay-prefixed subset of aggregate provenance. Shared config, preregistration, and frozen-parameter hashes must still match exactly.
- **Result:** Per-assay episode checksums now validate against the existing aggregate; no test episodes are recomputed.

### Phase 10 resolution

- Report input checks now distinguish dev-frozen tuning provenance from held-out test provenance while checking their shared config, seed count, and preregistration metadata; episode hashes are verified against their assay-local inventory.
- The saved-real-JSON report, README block, model card, demo script, figure manifest, and figures were regenerated. Re-rendering all generated outputs produced no byte changes.
- Focused report/provenance/scope tests and the claims audit passed, including a temporary hand-edited README number that the numeric-source audit rejected.
- The full regression suite passed. `validate_tables.py`, `leakage_audit.py`, and `claims_audit.py` retain the exact Phase 0 baseline limitations: unavailable checkout-local processed/split tables and the protected `app/app.py` disclaimer mismatch. No protected behavior or registered benchmark evaluation was changed.

## Phase 11 mutation harness detection

- **Symptom:** The intentionally flipped UCB-sign mutant caused its focused test assertion to fail, but the harness reported a subprocess failure instead of a killed mutant.
- **Hypothesis:** The harness expected pytest's verbose separator summary, while quiet mode prints a `FAILED <nodeid>` line followed by a compact summary.
- **Change:** Detect the explicit pytest failed-node summary; import/collection errors still do not count as mutant kills.
- **Result:** Rerun the full mutation matrix and require assertion-failure evidence for every mutant.

## Phase 11 clean-clone CLI import path

- **Symptom:** The fresh clone installed requirements and passed all 129 loop tests, then the real CLI smoke failed with `ModuleNotFoundError: No module named 'xynapse'` while preparing the verified PTEN observation.
- **Hypothesis:** The parent clean-clone checker process did not include the cloned repository's `src` directory on `sys.path`; the CLI subprocess did.
- **Change:** Resolve and temporarily prepend the clone's `src` path before importing its mutation parser; use that clone path for the checked import.
- **Result:** The clean-clone rerun passed after installing requirements: all loop tests passed, the CLI completed init/propose/ingest/propose with one archive-checksum-verified PTEN measurement and the provenance-verified pool, and the headless Streamlit health endpoint returned `ok`. The first failed attempt remains documented here; no benchmark evaluation was repeated.

## v2 V0 regression baseline — stale scratch artifacts

- **Symptom:** The first full regression run failed 2 tests because `reports/loop/v2/diagnosis_v2.json` placed hashes of `reports/loop/aggregated.json` and a derived episode manifest in `dataset_checksums`; the legacy provenance audit only recognizes source-data checksums from `DATA_INVENTORY.json`.
- **Hypothesis:** The uncommitted diagnosis artifact was stale and its writer conflated input datasets with derived evidence artifacts. The saved episodes remain provenance-referenced separately.
- **Change:** Keep only the verified feature/label inputs in `dataset_checksums`; store the aggregate and derived episode-manifest hashes in `source_artifact_checksums`. Regenerated the diagnosis from the supplied real data root.
- **Result:** Diagnosis regenerated from 720 saved v1 episodes and reports `H1 supported`; the next full suite still fails on the separate stale family-search artifact.

- **Symptom:** The second full regression run failed 2 tests on uncommitted `family_search_v2.json`, whose checksum set included a config hash absent from the v1 inventory and whose result said the release was not found, despite the explicitly supplied release directory existing.
- **Hypothesis:** This is obsolete search scratch from a run that ignored the now-explicit human input; it cannot represent F0 inventory or a release-provenance decision.
- **Change:** Log the disposition in `WORKLOG.md`/`DECISIONS.md`, discard only the stale search output, missing-release note, and search-only helper, then perform F0 from the supplied path as required.
- **Result:** Rerun the full regression suite after cleanup; no tests are to be weakened or skipped.
- **Resolution:** Removed only the obsolete uncommitted search scratch. The final full suite passes (`271 passed`); the baseline is captured by `scripts/loop_v2_baseline.py` in `reports/loop/v2/baseline_v2.json` and `docs/loop/v2/BASELINE_V2.md`. `loop_claims_audit.py` passes. Legacy audits retain baseline failures: `validate_tables.py` reports feature/protein membership mismatches, `leakage_audit.py` cannot find checkout-local `data/interim/split_assignments.parquet`, and `claims_audit.py` flags the protected `app/app.py` disclaimer. No existing test or protected behavior was weakened.

## F0 family-inventory generation

- **Symptom:** The first regenerated family inventory stopped with `NameError` while building the leakage dataset ID.
- **Hypothesis:** The new field referenced a helper-local training list instead of the already-available inventory count.
- **Change:** Use `leakage["training_assay_count"]`, which is derived from the verified training inventory.
- **Result:** Regeneration and `--check` both pass; the leakage artifact contains the complete TP53-to-training comparison set. Focused family tests pass; full F0 regression and audits are pending.

## F0 provenance regression and audit

- **Symptom:** The first full suite after generating F0 failed two provenance tests because the report artifacts mixed hashes of source datasets with hashes of inventory/report files in `dataset_checksums`.
- **Hypothesis:** The legacy audits intentionally accept dataset hashes recorded by the protected `DATA_INVENTORY.json`; new v2 inventory and derived report hashes are source-artifact checksums, not datasets.
- **Change:** Split verified source-data hashes into `dataset_checksums` and generated/derived hashes into `source_artifact_checksums`; added the standard disclaimer to the generated quarantine note after the legacy claims audit identified its absence.
- **Result:** Focused provenance/family checks pass; the full regression passes (`292 passed`); `loop_claims_audit.py` and v1 report `--check` pass. The legacy claims audit has only the documented protected `app/app.py` disclaimer failure. `validate_tables.py --dir <supplied processed/>` reproduces the baseline feature/protein membership mismatch, and `leakage_audit.py` reproduces the missing checkout-local split-assignment file. No tests were weakened.

## V2 orientation fixture threshold

- **Symptom:** The first posterior orientation fixture produced `P(s=+1)=0.9395`, below its registered well-separated fixture assertion.
- **Hypothesis:** The generated fixture had too few labels to make the expected posterior concentration reliable; this did not indicate a normalization or sign-symmetry defect.
- **Change:** Increased fixture sample size while keeping the posterior threshold unchanged.
- **Result:** Focused v2 feature/meta/posterior tests pass (`24 passed`); mixture probabilities normalize and sign reversal swaps orientation weights.

## V3 implementation test failures

- **Symptom:** The first V3 focused run failed acquisition/simulation tests because the posterior predictor received a position design containing only labeled rows while scoring the full candidate pool.
- **Hypothesis:** The fitter's returned position matrix was correctly shaped for the training observations but was reused for candidate prediction.
- **Change:** Keep the labeled design only for posterior fitting and construct the active position design across the full pool for scoring; add row-alignment coverage.
- **Result:** The acquisition/simulation failures cleared; the focused suite passed (`80 passed`) and the full regression passed (`341 passed`).
- **Symptom:** The first orientation-reliability fixture did not produce a sufficiently separated positive-orientation posterior.
- **Hypothesis:** The fixture had a weak prior relative to its response scale and a mixed ordering of informative anchor values.
- **Change:** Make the fixture explicitly well-separated with a stronger planted anchor prior and informative labels; retain the original posterior probability and direction thresholds.
- **Result:** The orientation posterior moves toward the planted positive orientation; all calibration tests pass. No real-data evaluation was used to tune this fixture.

## V4 timing initialization

- Symptom: The first timing-only run stopped while preparing pools because the Tier-1 schema repeats the mutation key column wt.
- Hypothesis: Concatenating key and feature column lists without de-duplication created a non-unique DataFrame column label before the assay merge.
- Change: Use a stable de-duplicated key-plus-feature column tuple at both parquet loading and proposal preparation.
- Result: The attempt ended before fitting a prior or timing an episode; no evaluation metric or performance artifact was produced. Rerun the checksum-verified timing-only script after the fix.

## V4 real meta-fit convergence

- Symptom: The leakage-excluded real stability meta-fit reached its configured EM iteration ceiling without convergence; no evaluation metric was computed.
- Hypothesis: The timing fit required more EM updates than the initial V0 configuration allowed.
- Change: Increased the configured EM iteration ceiling before pre-registration and repeated the timing-only real fit without inspecting performance outcomes.
- Result: The repeated stability fit converged; the function fit also converged. Exact measured iterations and seconds are generated in reports/loop/v2/timing_v4.json and docs/loop/v2/COMPUTE_PLAN.md.
