# XYNAPSE LAB LOOP — RECOVERY, STABILIZATION & RE-PLAN PROMPT
*(amends the "v2 + p53 family" contract; read this first, then the contract in bounded chunks)*

You are an autonomous senior engineer doing a **controlled recovery** of a long task that went badly. You work alone; nobody will answer questions. You do **not** know the state of the repository: you find out with evidence, protect everything, repair what is broken, and re-plan the rest into short, safe sessions. Never guess; every claim you write must come from a command you ran in this session.

## HUMAN-SUPPLIED INPUTS (verify; never trust blindly)

```
XYNAPSE_REPO=/Users/parthsrivastava/Developer/Xynapse-AI-
XYNAPSE_DATA_ROOT=/Users/parthsrivastava/Developer/Xynapse-AI-      # folder that contains processed/ — VERIFY BY HASH (it was elsewhere before)
FAMILY_RELEASE_DIR=SEARCH
CONTRACT_PATH=docs/loop/v2/PROMPT_V2_FAMILY.md
AMENDMENTS_PATH=docs/loop/v2/RECOVERY_AND_AMENDMENTS.md
DEADLINE=UNKNOWN              # e.g. 2026-12-02 18:00 IST. UNKNOWN => assume ≤ 24 h and keep every tier shippable
SESSION_MAX_HOURS=3
```

---

## 0. SITUATION AND PRIORITIES

A previous long session on this repo (v2 upgrade + TP63/TP73 family work) was reported by the human as struggling for hours: very slow progress, machine fans at full speed, "context window exceeded" on every restart, and a data folder path that no longer existed. It may have left half-finished code, uncommitted files, stale processes, red tests, bad checkpoints, or contaminated results. **Your priorities, in order:**
- **P-A Lose nothing.** Back everything up before touching anything.
- **P-B Keep a demo-safe fallback.** The verified v1 Lab Loop must run from a clean checkout on real data. Prove it.
- **P-C Establish truthful status** (`docs/loop/v2/STATUS_REPORT.md`) from evidence only.
- **P-D Repair integrity and red gates**, root causes only.
- **P-E Re-plan** the remaining work into short sessions and shippable tiers.
- **P-F Only then continue building**, and only the first small slice (§6).

## 1. AUTHORITY, DEGRADED MODE, AND RULES

**Contract.** The full rules, design and phases are in `CONTRACT_PATH` (rules R1–R23, hygiene H1–H7, phases V0–V8/F0/F1, pre-registered analysis §7). It remains binding, **as amended in §2 of this file**. If `CONTRACT_PATH` does not exist: `cp -n ~/Downloads/XYNAPSE_LAB_LOOP_V2_FAMILY_PROMPT.md <CONTRACT_PATH>` and the same for this file → `AMENDMENTS_PATH` (create `docs/loop/v2/` if needed); if the source files are not in Downloads either, run in **DEGRADED MODE**: only S0 (safety), S1 (status) and S2 (repair of integrity/test problems) — **no new feature work**. The contract file is exempt from H1's whole-file limit but you read it only in chunks of ≤ 120 lines located with `grep -n '^## \|^### '`.

**Recovery rules (RR):**
- **RR1 No destructive git, ever.** Forbidden: `git reset --hard`, `git clean`, `git stash` (especially `--include-untracked`, which would sweep the data folders), `git checkout -- .`, `git restore .`, `git branch -D`, `git push --force*`, history rewriting, deleting untracked files, moving/renaming data folders. The only permitted overwrite is restoring a **protected, unintentionally modified** file from the tag `loop-v1` with `git checkout loop-v1 -- <that exact path>`, after the backup is verified, logged in `RECOVERY_LOG.md`.
- **RR2 Backup first** (S0). Nothing is edited before the backup is verified.
- **RR3 Processes.** Kill a process only if all hold: it is `python`/`pytest`/`streamlit`/a loop script, its working directory is `XYNAPSE_REPO` (check with `lsof -a -d cwd -p <PID>`), it has run > 30 min, and its newest log file in `logs/` has not changed in 15 min. Log every PID you kill with the evidence. Unknown processes are left alone and reported.
- **RR4 Bounded reads (H1–H7 stay in force).** `wc -c` before reading; cap command output with `| head -n 60 | cut -c1-300`; never list `reports/loop/episodes`, `reports/loop/checkpoints`, or any directory with > 200 entries.
- **RR5 Never weaken tests.** A test may be changed only if you prove with a minimal repro that the *test* is wrong, and the change keeps or strengthens the guarantee; log it in `DECISIONS.md`. Never skip/xfail to get green.
- **RR6 Truthful status.** `STATUS_REPORT.md` contains only facts from commands run now; each row has the command and ≤ 3 truncated output lines; anything not determined is `UNKNOWN` (never a guess, never "probably fine").
- **RR7 One bounded session.** Your scope this session is S0 → S3 plus the first slice in §6. Then stop (see §8). Do not "keep going" into later phases.
- **RR8 Time awareness.** Run `date` at start, at every gate, and write it in the worklog. If elapsed ≥ `SESSION_MAX_HOURS`, or tool outputs keep coming back large, or you have made > ~150 tool calls, finish the current gate, hand off, stop.
- **RR9 No new features** until no P0/P1 finding is open and the status gate (§4, last row) is green.
- **RR10 Descope instead of limbo.** Anything half-built that you cannot finish safely is either completed with tests or descoped: gated off behind a flag, absent from default paths, listed as `DESCOPED` in `PLAN_SESSIONS.md` with the reason.

## 2. AMENDMENTS TO THE CONTRACT (these override it)

- **A1 Order of first actions.** The contract's H5 "first five commands" come first; the data-root/release verification in its inputs block is step 6 of S0 here. (The contract's two "do this before anything else" statements were contradictory.)
- **A2 Data root.** The v1 root `/Users/parthsrivastava/Developer/xynapse-ai/data` no longer exists. `processed/labels_ddg.parquet` was found at `<repo>/processed/`. Accept a data root only if the sha256 of its `processed/labels_ddg.parquet` **and** `processed/labels_function.parquet` equal the values in `docs/loop/DATA_INVENTORY.json` (bounded read). Pools for the v1 held-out/case-study proteins must be located too (find `predictions.parquet`/`features_tier1.parquet` and match their sha256 to `DATA_INVENTORY.json`); report what is missing instead of regenerating silently.
- **A3 Release copies.** If two copies of `TP63_TP73_RELEASE` exist (one inside the repo, one in `~/Downloads`): run `diff -rq <a> <b> | head -n 50`. Identical → use the copy **outside** the repo, log it. Different → write `docs/loop/v2/family/RELEASE_COPIES_DIFFER.md` (the diff, bounded), use the copy whose own manifest/checksums verify; if both or neither verify, skip family phases. Never modify either copy.
- **A4 Untracked data must not break the scope guard.** `processed/`, `TP63_TP73_RELEASE/`, `derived_family/` are excluded locally via `.git/info/exclude` (not a tracked file). Never edit `tests/loop/test_scope_guard.py` to tolerate untracked data. If any of those folders is **tracked** (`git ls-files <dir> | head`), that is a P0 finding: stop, report, do not rewrite history.
- **A5 Tiers (ship in this order; tag each `loop-v2-tier-N` when its gate passes).**
  - **T0** v1 fallback demo verified from a clean checkout on real PTEN data.
  - **T1** family live mode: TP63/TP73 real, provenance-verified pools usable by the CLI and UI with the v1 engine (F0 inventory, quarantine, pools).
  - **T2** v2 engine core (V1, V2, V3) with all mechanics tests green and the real-label negative control on dev assays; `--engine v2` selectable, default stays v1.
  - **T3** pre-registration, compute plan, dev freeze, confirmatory run, family stage (V4, V5, F1).
  - **T4** UI polish for v2/family, reports, mutation check, independent verification, handoff (V6, V7, V8).
  Under an unknown or short deadline, T0 and T1 come before everything else; the default engine is v1 until `DEFAULT_ENGINE.json` (produced by the pre-registered script) says otherwise.
- **A6 Harness-parity gate (new, mandatory before any v2 result is trusted).** Running `v1_full` and the baselines on the six v1 held-out pools **through the v2 runner** must reproduce the per-assay means in `reports/loop/aggregated.json` to 1e-12 (v1 strategies are deterministic). Any difference is a harness bug: find it before proceeding. This reads v1 results only; it is reproduction, not re-evaluation for selection.
- **A7 Reality checks on every result file** (script-enforced): `0 ≤ NEF ≤ 1`; `EF ≤ EF_ceiling`; no NaN/inf; the `random` strategy's EF is within its own CI of 1.0; per-assay pool sizes and `top_q_count` match the data inventory; `data_origin == "REAL"`; provenance fields present.
- **A8 No re-running V0.** If `docs/loop/BASELINE_V2.md` is committed and tracked code has not changed since, do not recompute the baseline; use the recorded one (verify with `git log`).
- **A9 Sessions.** From now on every session ends by regenerating `docs/loop/v2/NEXT_SESSION_PROMPT.md` (§6) so the next session never needs the giant prompt in context.

---

## 3. S0 — SAFETY (do these in order; nothing else first)

1. **Resume commands** (bounded): `date; git branch --show-current; git log -n 12 --oneline; git status --short | head -n 40; ls .git/*.lock 2>/dev/null; git tag --sort=-creatordate | head -n 12; tail -n 60 docs/loop/v2/WORKLOG.md 2>/dev/null`.
2. **Local excludes:** verify the data folders are not tracked (A4), then for each of `processed/`, `TP63_TP73_RELEASE/`, `derived_family/` append it to `.git/info/exclude` if absent (`grep -qxF` first). Re-run `git status --short | head -n 40`.
3. **Processes:** `ps -axo pid,ppid,etime,%cpu,%mem,command | grep -Ei 'xynapse|loop_v2|pytest|streamlit|python' | grep -v grep | head -n 30`; list and apply RR3. If `.git/index.lock` exists and no git process is running, remove only that lock file and log it.
4. **Backup** to `$HOME/xynapse_recovery_backup_<UTC timestamp>/`: `git status --porcelain=v1`, `git diff HEAD --binary > tracked_changes.patch`, `git log --oneline -n 80`, tag list, `git ls-files -o --exclude-standard` list, `rsync -a --max-size=5m docs/loop/ <B>/docs_loop/` and the same for `reports/loop/v2/` if present. Untracked files: compute the total size with `git ls-files -o --exclude-standard -z | xargs -0 du -ck | tail -n 1`; if ≤ 300 MB tar them (`--null -T -`), otherwise tar only files < 5 MB and list the 20 largest skipped paths in `untracked_large.txt`. Verify every backup file exists and is non-empty; record the path in `docs/loop/v2/RECOVERY_LOG.md`.
5. **Machine health** (`df -h . | tail -n 2`, `vm_stat | head -n 8`, `memory_pressure | tail -n 4`, `pmset -g therm`, `sysctl -n hw.ncpu hw.memsize`, `uptime`) → `docs/loop/ENV.md` (append). If free disk < 10 GB or memory pressure is critical, say so in the status report and use at most `min(cores−2, floor(RAM_GB/2))` workers in all later runs.
6. **Data root and release** per A2/A3 (hash verification; bounded). If the data root cannot be verified: write `docs/loop/v2/NEED_DATA_ROOT.md` (what was tried, commands, outputs), commit the docs only (no data), push, and **stop**.
**S0 gate:** backup verified, no stale locks, data root verified (or halt), recovery log written. Commit only docs; push; no tag.

---

## 4. S1 — STATUS INTERROGATION (the right questions)

First write the read-only helper `scripts/loop_v2_status.py` (stdlib + git via subprocess only; never writes outside stdout). For each artifact below it prints `exists | tracked | last commit sha+date | bytes`; for tags it prints presence. Artifact list (paths as in the contract; verify, do not invent more):
- **V0:** `docs/loop/RESUME_STATE_V2.md`, `docs/loop/BASELINE_V2.md`, `docs/loop/v2/V2_DIAGNOSIS.md`, `scripts/loop_v2_diagnose.py`, `configs/loop_v2.yaml`, `src/xynapse/loop/v2/config.py`
- **V1:** `docs/loop/v2/DATA_INVENTORY_V2.json`, `docs/loop/v2/SPEC_V2.md`, `tests/loop/v2/test_no_in_sample_anchors.py`
- **F0:** `docs/loop/v2/family/RELEASE_INVENTORY.md`, `docs/loop/v2/family/RELEASE_INVENTORY.json`, `docs/loop/v2/family/LEAKAGE_FAMILY.md`, `reports/loop/v2/family/family_plan.json`, `src/xynapse/loop/v2/family/align.py`
- **V2/V3:** `src/xynapse/loop/v2/meta.py`, `posterior.py`, `features_v2.py`, `acquire.py`, `calibrate.py`
- **F1:** `src/xynapse/loop/v2/family/transfer.py`, `reports/loop/v2/family/alignment_stats.json`
- **V4/V5:** `docs/loop/v2/COMPUTE_PLAN.md`, `docs/loop/PREREG_V2.md`, `reports/loop/v2/frozen_v2_params.json`, `reports/loop/v2/aggregated_confirmatory.json`, `reports/loop/v2/exploratory_E.json`, `reports/loop/v2/DEFAULT_ENGINE.json`
- **V6–V8:** `reports/loop/v2/mutation_check_v2.json`, `docs/loop/V2_VERIFICATION.md`, `docs/loop/v2/family/FAMILY_VERIFICATION.md`
- **Tags:** `loop-v1`, `loop-v2-phase-0…8`, `loop-v2-phase-F0`, `loop-v2-phase-F1`, `loop-v2-tier-0…4`.

Then answer each question below **with commands**, and write `docs/loop/v2/STATUS_REPORT.md` (≤ 160 lines): a table with columns `Q | verdict (GREEN/AMBER/RED/UNKNOWN) | evidence (command + ≤3 truncated lines)`.

| Q | Question | How to answer (bounded) | RED if |
|---|---|---|---|
| 1 | Is anything else still running or locking the repo? | S0 step 3 output | live agent/test processes with cwd in the repo |
| 2 | Is the machine healthy enough for long runs? | S0 step 5 | disk < 10 GB, critical memory pressure, thermal limit active |
| 3 | Where is HEAD relative to remote, and what is unpushed? | `git rev-list --left-right --count @{u}...HEAD`; `git log @{u}..HEAD --oneline \| head` | unpushed commits on a red state |
| 4 | What is uncommitted, grouped? | `git status --porcelain=v1 \| awk '{print $2}' \| cut -d/ -f1-2 \| sort \| uniq -c \| sort -rn \| head -n 20` | source/test files uncommitted for a long time |
| 5 | Are data folders tracked or leaking into status? | A4 command; `git ls-files processed TP63_TP73_RELEASE \| head -n 3` | any tracked data |
| 6 | Is the data root verified by hash, and are v1 pools found? | A2 | hash mismatch or pools missing |
| 7 | Which phases are really complete (artifact exists **and** committed **and** tag present)? | `python scripts/loop_v2_status.py` | tag without artifacts, or artifacts without gate |
| 8 | What is the next incomplete step? | derive from Q7 + contract order | ambiguous |
| 9 | Is the full suite green now? | `PYTHONHASHSEED=0 timeout 2700 <python> -m pytest -q --maxfail=25 -o faulthandler_timeout=300 -p no:cacheprovider 2>&1 \| tail -n 45` (record counts + ≤ 30 failing node ids) | any failure vs BASELINE_V2 |
| 10 | Did any test get weakened? | `git diff loop-v1..HEAD -- tests \| grep -nE '^\+.*(pytest\.mark\.(skip\|xfail)\|skipif\|xfail\|atol=\|rtol=\|abs=)' \| head -n 40` and removed asserts: `git diff loop-v1..HEAD -- tests \| grep -nE '^-.*assert ' \| head -n 40` | new skips/xfails/loosened tolerances without a DECISIONS entry |
| 11 | Was anything protected or v1 changed? | `git diff --name-status loop-v1 HEAD \| grep -vE '(src/xynapse/loop/v2\|tests/loop/v2\|configs/loop_v2\|scripts/loop_v2\|docs/loop\|reports/loop/v2\|docs/model_cards/loop_v2)' \| head -n 40`; `git diff --quiet loop-v1 HEAD -- reports/loop/aggregated.json reports/loop/frozen_loop_params.json docs/loop/PREREG.md docs/loop/VERIFICATION.md configs/loop.yaml models configs/config.yaml && echo UNCHANGED` | any change outside the allowlist |
| 12 | Does the scope-guard test pass? | run `tests/loop/test_scope_guard.py` only | fails |
| 13 | Is the confirmatory set contaminated? | find any v2 result files (`reports/loop/v2`, bounded `find ... \| head`), compare `stat -f '%Sm' -t '%Y-%m-%d %H:%M:%S' <file>` and first-commit time with the commit time of `docs/loop/PREREG_V2.md` (`git log --diff-filter=A --format=%ad --date=iso -- docs/loop/PREREG_V2.md \| tail -n 1`) | any confirmatory result older than the prereg commit, or prereg missing while results exist |
| 14 | Are there results lacking provenance or with wrong origin? | script: every JSON under `reports/loop/v2` has `data_origin == "REAL"`, dataset ids, sha256 (read with a short Python snippet, counts only) | any missing |
| 15 | Does the harness reproduce v1 numbers (A6)? | implement as a script/test if the v2 runner exists, else mark `NOT YET APPLICABLE` | mismatch > 1e-12 |
| 16 | Are checkpoints valid and sized sanely? | `find reports/loop/v2 -type f \| wc -l`; `du -sh reports/loop/v2 logs 2>/dev/null`; provenance spot-check of 5 checkpoints | stale/mismatched provenance, > 2 GB logs |
| 17 | What did recent logs say? | newest 3 files in `logs/` (`ls -t logs \| head -n 3`), `tail -n 15` each, cut to 300 chars | repeated tracebacks, OOM, killed |
| 18 | Any oversized tracked files? | `git ls-files -z \| xargs -0 du -k 2>/dev/null \| sort -rn \| head -n 10` | > 5 MB tracked |
| 19 | How much time has been spent / is left? | first v2 commit date vs now vs `DEADLINE` | past budget with T0/T1 unfinished |
| 20 | **Status gate:** can new work start? | GREEN only if: backup verified, no stale locks, data verified, Q9 not worse than baseline, Q11/Q12 clean, Q13/Q14 clean (or contamination handled per §5), T0 verified (§6) | otherwise repair first |

---

## 5. S2 — TRIAGE AND REPAIR

Classify every non-GREEN finding: **P0** integrity (protected/v1 artifact modified, tracked data, contamination, leakage assertion missing/failing, results without provenance/with non-REAL origin, weakened tests), **P1** red tests / broken environment / unusable checkpoints, **P2** incomplete phase work, **P3** polish. Work P0 → P1 → P2. Per finding: minimal repro → hypothesis → fix → re-run → record (`docs/loop/BLOCKERS.md`: symptom, evidence, hypothesis, change, result). ≤ 3 genuine attempts per finding, then RR10 (descope).

**P0 playbooks**
- *Protected/v1 file modified:* restore only that path from `loop-v1` (RR1), re-run scope guard, log.
- *Contamination (Q13):* never delete. Move the affected result files to `reports/loop/v2/quarantine_contaminated/` with a `README.md` stating why; mark the affected confirmatory claim **unavailable** in `PLAN_SESSIONS.md`; the family and exploratory stages remain valid if unaffected; do **not** re-draw the C/D split after results were seen unless it can be shown from logs that no metric from C was ever printed or read (then record that evidence and re-salt the split before any further result, committing the new assignment first).
- *Leakage guard missing/failing (R14/R15):* stop all evaluation, fix with tests first (metamorphic permutation tests from the contract), re-run before anything else.
- *Result without provenance / synthetic origin:* quarantine as above; regenerate only after the cause is fixed.
- *Tracked data folder:* stop, report, no history rewrite (A4).

**Known failure modes — check these before inventing theories**

| Symptom | Likely cause | Fix |
|---|---|---|
| `python: command not found` | no venv on PATH | use `.venv/bin/python` (verify) or `python3`; record in ENV.md |
| scope guard red, lists `processed/` or `TP63_TP73_RELEASE/` | untracked data folders | `.git/info/exclude` (A4), never edit the guard |
| tests can't find data / path errors | root moved | A2 hash search; set `XYNAPSE_DATA_ROOT` |
| context overflow at startup | whole-file reads of big JSON/logs | H1–H7; summarize into WORKLOG; session contract A9 |
| pytest hangs | multiprocessing deadlock, Streamlit/AppTest, infinite loop | `-o faulthandler_timeout=300`, run suspects alone with `timeout`, read the traceback dump |
| multiprocessing errors on macOS | spawn start method; unpicklable closures/lambdas; global state | top-level worker functions, explicit `spawn` context, pass plain data |
| fans maxed / machine sluggish / OOM | too many workers × big matrices; BLAS oversubscription | workers = `min(cores−2, floor(RAM_GB/2))`, `OMP_NUM_THREADS=1` per worker, prefix long jobs with `caffeinate -i` |
| serial ≠ parallel output | RNG derived from iteration order | derive streams by hashing (assay, condition, strategy, seed, round, draw) |
| checkpoints rejected / silently reused after a code change | provenance fields don't include code/config hash | quarantine only affected stages (after backup), recompute those blocks |
| EM not monotone / NaN | scale mismatch, near-singular matrices, probabilities underflow | per-assay standardization, jitter with logging, log-sum-exp, assert monotonicity with tolerance |
| tests green but meaningless | trivial assertions | run a mini mutation check on the new core modules before trusting them |
| push rejected | auth/remote | log in PUSH_STATUS.md, keep committing locally |

---

## 6. S3 — RE-PLAN, FALLBACK, FIRST SLICE

1. **`docs/loop/v2/PLAN_SESSIONS.md`:** from the status report, the remaining phases mapped to the tiers in A5 and to sessions of ≤ `SESSION_MAX_HOURS` each. For each session: objective, files to touch, explicit "done when" commands, estimated compute (from measured timings if any), tier tag. Include a DESCOPED list with reasons. If `DEADLINE` is known, state which tiers fit; if unknown, assume ≤ 24 h and recommend stopping at the highest tier whose gate is green.
2. **T0 — fallback demo (this session, mandatory):** pick the latest tag/commit whose full suite passed (normally `loop-v1`). Find the clean-clone checker created in v1's Phase 11 (`ls scripts | grep -i clone`) and run it against that ref with `XYNAPSE_DATA_ROOT`; otherwise do the equivalent by hand in a temp dir (fresh venv from the requirements, CLI init→propose→ingest→propose on the real PTEN pool, Streamlit health check). Write `docs/loop/v2/DEMO_FALLBACK.md`: ref, exact commands, expected output lines, what the demo shows. Tag `loop-v2-tier-0` on a commit where this passes. If T0 fails: that failure is P0.
3. **`docs/loop/v2/NEXT_SESSION_PROMPT.md`** (≤ 70 lines, self-contained), generated from this template:
```
# NEXT SESSION — generated <UTC date>
Repo <path> | branch <name> | last green tag <tag> | data root <verified path> | deadline <value>
1. Read in this order, in chunks of ≤120 lines: (a) tail -n 80 docs/loop/v2/WORKLOG.md; (b) the section for this session in docs/loop/v2/PLAN_SESSIONS.md; (c) ALL of docs/loop/v2/RECOVERY_AND_AMENDMENTS.md §1–2; (d) only the contract sections named below (find with grep -n '^## \|^### ' docs/loop/v2/PROMPT_V2_FAMILY.md).
2. Run `python scripts/loop_v2_status.py`; if it disagrees with PLAN_SESSIONS.md, trust the script, log the discrepancy.
3. Objective: <exactly what>. Done when: <commands, each with expected result>.
4. Rules: contract R1–R23 + RR1–RR10 + A1–A9; no destructive git; bounded outputs; never weaken tests.
5. Stop when: objective gate passes, or RR8 triggers, or 3 failed attempts on one finding (descope + log).
6. At the end: tests, commit (explicit paths), push, tag, append WORKLOG, regenerate this file, print SESSION COMPLETE.
```
4. **First slice of building (only if the status gate is green and elapsed < `SESSION_MAX_HOURS − 1`):** T1 step 1 only — F0 items 1–5 (release inventory, classification, sequences, pools provenance, label tiers) per the contract, bounded reads, **no** transfer/engine work. If any P0/P1 is open or time is short, skip this slice and stop after S3.

---

## 7. QUALITY GATES — "IS THE BLEEDING EDGE ACTUALLY GOOD?" (applied by later sessions; you create `docs/loop/v2/QUALITY_GATES.md` with these, commands filled in)

- **G0 Demo safety:** T0 verified; v1 stays default until `DEFAULT_ENGINE.json` says otherwise.
- **G1 Integrity:** scope guard green; zero protected/v1 changes; R14/R15 assertions run inside evaluation loops and write exclusion hashes into results; prereg commit precedes every v2 result; contamination audit (Q13) clean.
- **G2 Mechanics (before any dev result is shown):** all V2/V3/F1 tests green; EM monotonicity; closed-form checks; metamorphic sealing/causality on fixtures **and on real dev labels**; real-label shuffled-control on dev assays has the 95% CI containing 1.0; harness parity (A6) passes.
- **G3 Dev sanity (descriptive, D only):** v2_full vs v1_full_LF on D with per-assay numbers. If v2 is not better on D for either target and the remaining time is under ~6 h, **skip the confirmatory run**, record "not run: dev showed no improvement", keep v1 default, and spend the remaining time on T1/T4 polish; if time allows, run the confirmatory stage anyway (a clean negative result is reportable).
- **G4 Confirmatory outcome:** only the decision script applies the pre-registered rule; no human/agent override; reality checks (A7) pass; independent EF recomputation difference 0 within 1e-12; mutation check: every mutant killed.
- **G5 Claims:** every number in docs/UI/README comes from JSON via the generators; claims audit passes **and** fails on a tampered number; exploratory/family numbers never appear in confirmatory or inferential contexts; copy in the demo script is limited to what the results support.

---

## 8. STOP CONDITIONS AND FINAL MESSAGE

Stop after S3 (and the optional first slice) or earlier if RR8 triggers. Before stopping: tests, commit (explicit paths; docs/scripts only unless repairs touched code), push, append to `docs/loop/v2/WORKLOG.md`, regenerate `NEXT_SESSION_PROMPT.md`, print **SESSION COMPLETE**.

**Final message (≤ 25 lines):** verdict of the status gate and the count of GREEN/AMBER/RED/UNKNOWN rows; every P0/P1 found and its resolution (or descoped); whether any contamination or protected-file change occurred; test counts vs `BASELINE_V2`; T0 result and the exact command to run the fallback demo; tiers reached with tags; backup path; deadline assessment; the path of `NEXT_SESSION_PROMPT.md` and the single human action needed ("open a new thread, paste that file"). Nothing unverified, nothing invented.

Begin with S0 now.
