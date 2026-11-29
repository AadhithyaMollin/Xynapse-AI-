# Xynapse Lab Loop v2 Recovery Log

- **Session start (IST / UTC):** `Sun 29 Nov 2026 22:16:28 IST` / `2026-11-29T16:48:52Z`
- **Branch / HEAD at start:** `Innovation-prototyping` at `c056b32` (`3` commits ahead of `origin/Innovation-prototyping` `8ac13e7`)
- **Mode:** **DEGRADED MODE** — `docs/loop/v2/PROMPT_V2_FAMILY.md` does not exist in the repository and `~/Downloads/XYNAPSE_LAB_LOOP_V2_FAMILY_PROMPT.md` is not present in `/Users/parthsrivastava/Downloads/`. Only S0 (safety), S1 (status), S2 (repair of integrity/test problems), and S3 (re-plan, T0 fallback demo, next-session prompt) are permitted; **no new feature work**.

## S0 Safety Checklist

1. **Resume state & dirty working tree recorded before any edits:**
   - Modified tracked files observed: `app/app.py` (protected/v1), `scripts/claims_audit.py`, `tests/test_dashboard.py`.
   - Untracked files observed: `src/xynapse/dashboard_view.py`, `reports/loop/v2/checkpoints/` (~16 MB total untracked outside excluded data dirs).
2. **Local excludes (A4):**
   - Verified `git ls-files processed TP63_TP73_RELEASE derived_family` returned empty (none tracked).
   - `.git/info/exclude` already contains `processed/`, `TP63_TP73_RELEASE/`, and `derived_family/`.
3. **Processes & locks (RR3):**
   - `ps -axo pid,ppid,etime,%cpu,%mem,command | grep -Ei 'xynapse|loop_v2|pytest|streamlit|python' | grep -v grep` returned no matching running processes.
   - `.git/*.lock`: none found.
4. **Backup (RR2):**
   - Backup directory: `/Users/parthsrivastava/xynapse_recovery_backup_20261129T164852Z/`
   - Verified files present and sizes:
     - `docs_loop/` (rsync `--max-size=5m` of `docs/loop/`)
     - `reports_loop_v2/` (rsync `--max-size=5m` of `reports/loop/v2/`)
     - `git_log_80.txt` (`3.9K`)
     - `git_status_porcelain.txt` (`79B`)
     - `git_tags.txt` (`287B`)
     - `tracked_changes.patch` (`46K`, `git diff HEAD --binary`)
     - `untracked_list.txt` (`13K`)
     - `untracked_files.tar.gz` (`1.3M`, full tar of untracked files totaling `16172` KB <= 300 MB)
5. **Machine health:**
   - Recorded in `docs/loop/ENV.md`: `358Gi` free disk, `62%` memory free, `10` CPUs, `16 GiB` RAM; healthy (worker cap `8`).
6. **Data root & release verification (A2 / A3):**
   - Verified `XYNAPSE_DATA_ROOT=/Users/parthsrivastava/Developer/Xynapse-AI-`:
     - `processed/labels_ddg.parquet`: `19c7dfe3c2ac0d608209e4ca5e9c70936dc448cd3cf724288f0d0748d84af65f` (matches `docs/loop/DATA_INVENTORY.json`)
     - `processed/labels_function.parquet`: `c09f6d98281b4ce585a9673e4f3884bcf8eb4dbeb7968518ff135a94dd84392b` (matches `docs/loop/DATA_INVENTORY.json`)
     - `processed/features_tier1.parquet`: `35304ff669593fde16983dcc62cec11e86bfaa844346f1f366184c945f7b3fb2` (matches `docs/loop/DATA_INVENTORY.json`)
     - `processed/predictions.parquet`: `2968d132a23633d7f90c6a8c075d820893e6aa864782129e77c98a93136b6598` (matches `docs/loop/DATA_INVENTORY.json`)
     - `processed/proteins.parquet`: `d76d5fe18d6a6ca2d27abfbefb16fe9fd13516461d6aeff1225002526b431bf9` (matches `docs/loop/DATA_INVENTORY.json`)
   - **Missing from `processed/`:** `processed/lab_loop_pools/` (the 12 held-out pools listed in `pipeline_generated_pools` of `DATA_INVENTORY.json`, originally at `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/lab_loop_pools/`). Not regenerated silently per A2.
   - **TP63_TP73_RELEASE (A3):** `diff -rq TP63_TP73_RELEASE /Users/parthsrivastava/Downloads/TP63_TP73_RELEASE` exited `0` with no differences (identical). Per A3, use `/Users/parthsrivastava/Downloads/TP63_TP73_RELEASE` (outside repo) as canonical and leave both unmodified.

**S0 Gate passed at `Sun 29 Nov 2026 22:21:51 IST`:** backup verified, no stale locks or active processes, data root verified by hash, recovery log written.

