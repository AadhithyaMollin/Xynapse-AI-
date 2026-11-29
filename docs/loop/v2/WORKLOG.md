# v2 Worklog

- Resume check: branch `Innovation-prototyping`; HEAD `ca491ec`; working tree has uncommitted v2 draft files; no `loop-v2` tags found.
- Required resume listing shows `V2_DIAGNOSIS.md`, `diagnosis_v2.json`, and family search artifacts, but `WORKLOG.md` was absent; path-scoped git history search found no committed v2 paths, so these are untrusted scratch per H6.
- Last verified gate is v1 (`loop-v1`, `loop-phase-11`); v2 has no completed gate. Reconstructing from the git history and required status commands.
- Next: inspect supplied data/release roots and existing scratch artifact sizes; resume V0 only if required real data is available, otherwise take the specified safe stop.
- Data-root check: supplied `/Users/parthsrivastava/Developer/Xynapse-AI-` exists with `processed/`; both label parquet SHA-256 values exactly match `docs/loop/DATA_INVENTORY.json` (`19c7dfe3…af65f`, `c09f6d98…4392b`). No fallback search needed.
- Family-root check: supplied `/Users/parthsrivastava/Downloads/TP63_TP73_RELEASE` exists; prior `NEED_FAMILY_RELEASE.md` is uncommitted scratch and cannot govern F0.
- Wrote `docs/loop/v2/RESUME_STATE_V2.md` with branch/tag state, untrusted scratch inventory, verified roots, matching label hashes, and absent v1 follow-up files. The inventory's old path differs, but the supplied root's actual label hashes match exactly.
- Read bounded v1 context (large Markdown via ranges, inventory via structure only); confirmed environment uses `.venv/bin/python` because system `python` is absent. Next: inspect the V0-specific scratch code and establish the required baseline.
- First required full regression baseline: `264 passed, 2 failed` (67.98s); both failures came from the uncommitted v2 diagnosis report listing source-result hashes as dataset hashes, which the legacy audit correctly rejects. Separated raw dataset checksums from derived source-artifact hashes in the diagnosis script.
- Regenerated H1 from the supplied root (no fallback): saved v1 episode count `720`, verdict `H1 supported`. Second baseline still had 2 failures, now isolated to stale uncommitted family-search JSON; it claimed `not_found` despite the supplied release directory existing. Plan: log and discard the stale search scratch before rerunning the baseline.
- Logged the checksum separation and stale-family disposition in `docs/loop/DECISIONS.md` and `docs/loop/BLOCKERS.md`; discarded only the uncommitted `family_search_v2.json`, `NEED_FAMILY_RELEASE.md`, and search-only helper because they contradicted the explicit release path.
- Cleaned full regression baseline now passes: `266 passed in 40.10s`. Next: run the scope guard and mandated legacy audits, then record V0 baseline and finish the diagnosis gate docs.

Predictions are computational hypotheses, not experimental findings.

- V0 diagnosis is regenerated from explicit `XYNAPSE_DATA_ROOT`; JSON provenance separates verified input datasets from saved-result source hashes. H1 is `H1 supported` on 720 saved v1 episodes (exploratory only).
- Added `scripts/loop_v2_baseline.py` and its tests; it renders baseline JSON/Markdown from captured logs and verified inventory checksums. Final full suite: `271 passed in 39.84s`; focused scope/config/baseline checks: `12 passed`.
- Scope guard now tests explicit v2 allow paths and rejects working-tree changes to protected v1 paths, including `reports/loop/LOOP_REPORT.md` pending a later byte-identity exception. `loop_claims_audit.py` passes; legacy audit failures are preserved in baseline and `BLOCKERS.md` (table membership, absent split assignments, protected app disclaimer).
- Tightened v2 config type narrowing with `NoReturn` validation failures and string-key checking; focused tests pass. Language-server diagnostics for the config now show only an unresolved `yaml` import due to the editor interpreter environment; runtime tests in `.venv` pass.
- Final V0 rerun after these changes: full suite `271 passed in 38.68s`; focused scope/config/baseline tests `12 passed`; diagnosis and baseline reports regenerated. Next: inspect the explicit V0 diff, stage only V0 paths, commit, push, and tag.
- V0 source gate committed as `dcfd301` (`loop-v2(phase-0): complete V0 baseline and H1 diagnosis`); the pre-push documentation follow-up records this source commit. V0's input contract, diagnosis, config loader, baseline, and scope protections are complete.
- Verified the six previously held-out assay IDs against `docs/loop/PREREG.md`; H1 remains exploratory. Supplied family release remains uninspected until F0, which follows V1.
