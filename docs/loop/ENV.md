# Lab Loop environment (Phase 0)

Measurements were run in this checkout; values describe this machine/session only.

- OS: macOS Darwin 27.2, arm64.
- Python: `python3.12` is Python 3.12.16 at `/opt/homebrew/opt/python@3.12/bin/python3.12`; system `python3` is Python 3.9.6 and there is no `python` command. A project-local `.venv` was created with Python 3.12.16 and installed from `requirements.txt` constrained by `requirements.lock`.
- Hardware: 10 logical CPUs; 16 GiB physical memory reported by `sysctl`; PyTorch 2.12.0 reports MPS available and CUDA unavailable.
- Installed versions in `.venv`: numpy 2.4.6, pandas 2.3.3, scipy 1.15.3, scikit-learn 1.8.0, lightgbm 4.7.0, pyarrow 24.0.0, streamlit 1.57.0, matplotlib 3.10.9, pytest 9.2.0, torch 2.12.0. `streamlit.testing.v1.AppTest` imports successfully.
- Optional tools: `hypothesis`, `pytest-randomly`, `ruff`, and `mypy` are not installed. Property-style tests will use seeded parametrization; test-order checks will use reversed file order unless an existing project setup becomes available.
- HF cache: a snapshot for `facebook/esm2_t12_35M_UR50D` exists under `~/.cache/huggingface/hub/models--facebook--esm2_t12_35M_UR50D/`; the snapshot includes `model.safetensors`. This is a user cache, not a repository artifact.
- Network: a HEAD request to the exact already-documented `https://proteingym.org/download` URL timed out at the 5-second request timeout. This does not establish that all network hosts are unreachable; no data download was attempted.
- Local research data: `data/` and `data/processed/` are absent. Tracked demo/release/report Parquet files exist, but they are not raw assay labels and are not admissible benchmark data.

Ignored command logs are under `logs/loop_phase0_*.log` and are not to be committed.

Predictions are computational hypotheses, not experimental findings.

## R0 resume update — verified supplied real data

- Supplied processed tables were found at /Users/parthsrivastava/Developer/xynapse-ai/data/processed; the earlier Phase 0 statement that no local processed data existed described the state at that earlier inspection and is no longer current.
- The verified pool, label, assay, schema, and checksum inventory is in docs/loop/DATA_INVENTORY.md and DATA_INVENTORY.json.
- The ESM-2 cache contains a snapshot for facebook/esm2_t12_35M_UR50D with model.safetensors; the cached weights are external to the repository.
- Network proxy environment variables were recorded as presence only (values were not exposed): HTTPS_PROXY=UNSET, HTTP_PROXY=UNSET, NO_PROXY=UNSET, http_proxy=UNSET, https_proxy=UNSET, no_proxy=UNSET.
- Network probe commands used curl -sS -I --max-time 20 with output redirected and curl timing enabled. Every probe returned exit code, HTTP status, and elapsed time below.

| Host | Attempt | Command URL | Exit code | HTTP result | Curl seconds | Process seconds |
|---|---:|---|---:|---|---:|---:|
| proteingym | 1 | https://proteingym.org/download | 0 | 200 | 0.767979 | 0.777 |
| proteingym | 2 | https://proteingym.org/download | 0 | 200 | 0.161897 | 0.184 |
| proteingym | 3 | https://proteingym.org/download | 0 | 200 | 0.165016 | 0.186 |
| marks_hms | 1 | https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_substitutions.csv | 0 | 200 | 1.028562 | 1.051 |
| marks_hms | 2 | https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_substitutions.csv | 0 | 200 | 0.897639 | 0.921 |
| marks_hms | 3 | https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_substitutions.csv | 0 | 200 | 0.897726 | 0.921 |
| zenodo | 1 | https://zenodo.org/api/records/7992926 | 0 | 200 | 0.753308 | 0.775 |
| zenodo | 2 | https://zenodo.org/api/records/7992926 | 0 | 200 | 0.548001 | 0.571 |
| zenodo | 3 | https://zenodo.org/api/records/7992926 | 0 | 200 | 0.575903 | 0.598 |
| biorxiv | 1 | https://www.biorxiv.org/content/10.1101/2022.12.06.519132v1.full | 0 | 200 | 2.744369 | 2.766 |
| biorxiv | 2 | https://www.biorxiv.org/content/10.1101/2022.12.06.519132v1.full | 0 | 200 | 2.846371 | 2.869 |
| biorxiv | 3 | https://www.biorxiv.org/content/10.1101/2022.12.06.519132v1.full | 0 | 200 | 2.836040 | 2.858 |
| huggingface | 1 | https://huggingface.co | 0 | 200 | 0.066313 | 0.088 |
| huggingface | 2 | https://huggingface.co | 0 | 200 | 0.031585 | 0.053 |
| huggingface | 3 | https://huggingface.co | 0 | 200 | 0.029909 | 0.047 |

The recorded source hosts and Hugging Face hub were reachable during these probes. No labels or weights were downloaded during R0.

## Phase 7 frozen-inference runtime verification

- Active project environment: Python 3.12.16, numpy 2.4.6, pandas 2.3.3, scikit-learn 1.8.0, lightgbm 4.7.0.
- Frozen model metadata records numpy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, and lightgbm 4.7.0. The version difference is not hidden or treated as an assumption of compatibility.
- A local ignored scikit-learn 1.9.1 runtime overlay was used for a direct parity check. Frozen-model prediction outputs were bitwise identical across the compared runtimes for the generated held-out pools; recomputation also matched the supplied PTEN/TP53 predictions. No label values were used in this parity check.
- The currently inventoried held-out pool sidecars predate the materializer's runtime-version fields. Their prediction, feature, frozen-manifest, and bundle hashes are verified; the missing historical runtime field is recorded rather than retroactively inferred. New materializations record both inference and model-metadata library versions.
- Full dev-grid execution completed with the process pool reserving two logical CPUs and BLAS/OpenMP limited to one thread per worker. The captured run output is `logs/loop_phase7_dev_tuning_parallel.log`; it records all registered grid and calibration blocks completing. Serial/parallel output parity was verified byte-for-byte on a small test-fixture subset and a small real dev subset before the full parallel run (`logs/loop_phase7_parallel_parity_real.log`).
- Post-run verification found the complete expected grid/calibration checkpoint set under `reports/loop/checkpoints/dev-full`. Every JSON checkpoint declares `data_origin: REAL`, the same config hash, the registered full seed sequence, and dataset checksums; every compressed calibration residual matches its recorded byte count and SHA-256. The run generated `reports/loop/dev_tuning.json` and `reports/loop/frozen_loop_params.json`; both are REAL dev-only artifacts with matching config, datasets, checksums, and preregistration metadata. At the time of this verification, no test-split metrics had been computed and `reports/loop/aggregated.json` did not exist.
- Before held-out evaluation, `scripts/loop_evaluate_test.py` was changed to run episode tasks in a process pool that reserves two logical CPUs by default, writes each completed episode atomically, and reuses only checkpoints whose complete task/provenance metadata matches the registered run. The evaluator was checked for byte-identical serial/parallel outputs on a small real dev-only subset (both conditions and two strategies); the evidence is in `logs/loop_phase7_test_evaluator_real_dev_parity.log`. Focused fixture checkpoint/resume tests also pass; no held-out test metrics were accessed during this preflight.
- Held-out run resource preflight: `sysctl` reported 10 logical CPUs and 16 GiB physical RAM; `memory_pressure` reported 55% free system memory; `df -h .` reported 357 GiB available on the workspace volume. No competing loop-evaluation process was running. The planned process count is 8, leaving two logical CPUs free.
- The preregistered held-out run completed once in full mode using `timeout 3600 .venv/bin/python scripts/loop_evaluate_test.py --full --workers 8 --data-root /Users/parthsrivastava/Developer/xynapse-ai/data --prereg-commit 8f166fd61ba7ac5a3ae624f1c39692975c76221f --out reports/loop`; the complete output and per-episode checkpoint progress are in ignored `logs/loop_phase7_test_evaluation_full.log`. `reports/loop/aggregated.json` declares REAL origin, the frozen parameter checksum, preregistration SHA, dataset IDs/checksums, and per-assay coverage/label summaries.
- After that one-time evaluation, a provenance audit caught missing top-level fields in its episode-checkpoint wrappers. The wrappers were migrated from their own verified nested metadata; an explicit before/after digest check proved every embedded episode result unchanged. The audit now passes; no test metric was recomputed.
- A real dev-only causality check, with original values retained for queried variants and permutations restricted to remaining unqueried labels, produced identical proposal batches. Its evidence is in ignored `logs/loop_phase7_real_dev_causality.log`; no test-split labels were used for this check.

## V2 compute sizing (generated)

- Machine: macOS-27.2.1-arm64-arm-64bit (arm64), 10 logical CPUs, 16.0 GiB physical memory.
- Runtime: Python 3.12.16, NumPy 2.4.6, pandas 2.3.3; BLAS/OpenMP thread counts were capped at one for measured runs.
- Leakage-excluded real meta-fit timings: stability=5.600s/265 iterations/49 assays; function=1.329s/18 iterations/25 assays. Both timing fits converged; no prior artifact was retained.
- Real episode timings (seconds): stability/v2_full=0.027s; stability/v2_ucb=0.018s; stability/v2_no_position=0.020s; stability/v2_no_meta=0.041s; stability/v2_no_mixture=0.024s; function/v2_full=0.616s; function/v2_ucb=0.417s; function/v2_no_position=0.180s; function/v2_no_meta=0.619s; function/v2_no_mixture=0.602s.
- Real D first-batch checkpoint parity: assay 1GB4.pdb_A27K, 12 proposed keys; serial and parallel checkpoint bytes identical; no oracle labels or evaluation metrics were read.
- Planned workload uses 10 dev and 10 confirmatory seeds, 8 workers, and is estimated at 2495.7s including safety factors.
- Timing artifact SHA-256: `cfa4621202da6aed7c539bc74009ea54642d095b5fd4a7e687761f44f8e4a7b9`; processed input checksums are recorded in `reports/loop/v2/timing_v4.json`.

## Recovery S0 Machine Health (2026-11-29 22:18:52 IST / 2026-11-29T16:48:52Z)

- `df -h .`: `/dev/disk3s5` Size `460Gi`, Used `76Gi`, Avail `358Gi`, Capacity `18%`, Mounted on `/System/Volumes/Data`
- `vm_stat`: page size 16384 bytes; Pages free `8074`, active `313112`, inactive `312336`, speculative `79`, throttled `0`, wired down `190873`, purgeable `16753`, Pageins `49739226`, Pageouts `60139`
- `memory_pressure`: System-wide memory free percentage `62%` (not critical)
- `pmset -g therm`: returned `Error:Failed to get thermal warning level with error code 0xe00002bc` (no thermal warning/power status reported)
- `sysctl -n hw.ncpu hw.memsize`: `10` logical CPUs, `17179869184` bytes (16.0 GiB RAM)
- `uptime`: `22:18  up 13 days, 6 mins, 0 users, load averages: 2.87 2.64 2.58`
- Worker cap for parallel runs: `min(10 - 2, floor(16 / 2)) = 8` workers (`OMP_NUM_THREADS=1` per worker)
