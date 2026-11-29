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

Predictions are computational hypotheses, not experimental findings.
