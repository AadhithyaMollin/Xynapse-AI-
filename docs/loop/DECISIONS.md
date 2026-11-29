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

Predictions are computational hypotheses, not experimental findings.
