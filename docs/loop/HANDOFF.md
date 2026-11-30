# Xynapse Lab Loop handoff

## Release state

- Work is on `Innovation-prototyping`, not `main`. The space-separated branch spelling was invalid for Git; the hyphenated branch preserves the requested name. The base commit and the resume-time Git state are recorded in `BASE_SHA.txt` and `RESUME_STATE.md`.
- The real-data gate passed. Final inventory supports claim-grade cross-assay evaluation for stability and descriptive-only evaluation for function. The PTEN case study is a real-data demo and is excluded from held-out statistics; PTEN and TP53 remain case-study proteins.
- The registered test evaluation is complete and must not be rerun or retuned. The pre-registration commit is recorded in `PREREG.md`; the frozen test output is `reports/loop/aggregated.json`.
- The branch does not claim overall superiority. On the primary EF@B comparison, adaptive-full beats random on the held-out stability assays but loses to the deliberately favorable oracle-sign baseline across that cohort. Function results are mixed and descriptive-only. The machine-readable values, per-assay results, seed intervals, and sign-flipped condition are authoritative in `reports/loop/aggregated.json`.

## Data provenance

- `DATA_INVENTORY.json` and `DATA_INVENTORY.md` identify each scored pool, label source, row/key coverage, dataset checksum, frozen membership source, and model bundle checksum. The PTEN CLI smoke uses the recorded `PTEN_HUMAN_Matreyek_2021` archive member and verifies the archive checksum before selecting a real observation.
- The supplied data root is external to this repository. Raw datasets, cached model weights, and generated held-out pool tables were not staged or committed.
- Held-out pools were materialized with the frozen inference bundle. Frozen model files, thresholds, calibration, and prior evaluation artifacts were not modified.

## Completed phases and tags

The completed phase commits are tagged `loop-phase-0` through `loop-phase-5`, followed by `loop-phase-6-real` and `loop-phase-7` through `loop-phase-10`. Phase 11 adds the registered mutation harness, mutation evidence, and clean-clone verification. The final release tags are `loop-phase-11` and `loop-v1` on the completed branch tip.

The feature includes a provenance-checked candidate/observation loader, a low-N grouped Bayesian adapter, assay-direction inference, interval calibration, deterministic acquisition and baselines, sealed-oracle simulation, a resumable CLI, and a Streamlit Lab Loop page. Test-only fixtures are isolated under `tests/loop/`; product and report paths consume verified real inputs only.

## Exact entry points

From the repository root, with the supplied external data directory mounted at its verified path:

```bash
PYTHONPATH=src XYNAPSE_DATA_ROOT=/Users/parthsrivastava/Developer/xynapse-ai/data .venv/bin/streamlit run app/app.py
```

The existing dashboard launches with the Lab Loop page available. To inspect the real PTEN flow without using the browser first:

```bash
PYTHONPATH=src XYNAPSE_DATA_ROOT=/Users/parthsrivastava/Developer/xynapse-ai/data .venv/bin/python -m xynapse.loop init \
  --pool /Users/parthsrivastava/Developer/xynapse-ai/data/processed/predictions.parquet \
  --provenance docs/loop/DATA_INVENTORY.json --protein P60484 --target stability \
  --objective maximize --state /tmp/xynapse-pten-loop.json
PYTHONPATH=src .venv/bin/python -m xynapse.loop propose --state /tmp/xynapse-pten-loop.json --out /tmp/xynapse-pten-batch.csv
```

For a user assay CSV, use `python -m xynapse.loop ingest --state <state.json> --results <results.csv>`; the CSV schema and safety behavior are documented in `CLI.md`. `--allow-partial` should only be used after reviewing the printed row-level report.

Useful verification and report commands:

```bash
PYTHONHASHSEED=0 PYTHONPATH=src .venv/bin/python -m pytest -q -x --maxfail=5
PYTHONPATH=src .venv/bin/python scripts/loop_claims_audit.py
PYTHONPATH=src .venv/bin/python scripts/loop_mutation_check.py
PYTHONPATH=src .venv/bin/python scripts/loop_clean_clone_check.py --data-root /Users/parthsrivastava/Developer/xynapse-ai/data
```

The held-out benchmark has already run under the pre-registered protocol. Inspect `reports/loop/aggregated.json` and `LOOP_REPORT.md`; do not rerun the test split. The registered dev tuning results and frozen parameters are `reports/loop/dev_tuning.json` and `reports/loop/frozen_loop_params.json`.

## Verification evidence

- The final local full-suite and reversed-file-order runs passed; exact test totals and runtimes are in ignored logs `logs/loop_phase11_pytest_final.log` and `logs/loop_phase11_pytest_reversed_final.log`.
- The clean-clone run created a fresh Python environment, installed `requirements.txt`, passed the loop suite, completed real PTEN CLI init/propose/ingest/propose, and received `ok` from the headless Streamlit health endpoint. The successful output is `logs/loop_phase11_clean_clone_attempt2.log`. The first attempt's import-path defect and correction are documented in `BLOCKERS.md`.
- The mutation result JSON, generated from the committed source tree, records the complete kill table and its focused assertion evidence: `reports/loop/mutation_check.json`.
- `loop_claims_audit.py` validates the generated README/report text and real provenance. Phase 10 report regeneration was byte-identical. The final scope test checks the base SHA, allowlist, zero deletions, append-only progress, and README block boundary.
- The legacy `validate_tables.py`, `leakage_audit.py`, and `claims_audit.py` outcomes are unchanged from `BASELINE.md`: checkout-local input tables are absent for the first two, and the existing protected dashboard disclaimer does not match the legacy audit's exact string. These are not fixed by changing protected files.

## Interpretation and limitations

- The DMS-backed “lab” is a retrospective simulator using measured assay labels as an oracle; it is not a wet-lab experiment or prospective validation.
- The frozen 35M zero-shot signal is modest. Adaptation from measured assay labels is the intended source of useful personalization; the held-out primary results do not support claiming the proposed strategy beats every baseline.
- Acquired labels are selection-biased, so split-conformal coverage is not valid here. The reported interval adjustment is one variance-inflation scalar fit on dev episodes and evaluated on test episodes; coverage is empirical, not guaranteed.
- The ESM-2 pre-training exposure caveat and all repository model/data limitations remain applicable. Predictions are computational hypotheses, not clinical guidance or validated biological conclusions.
- The function held-out cohort is descriptive-only under the preregistered assay-count rule. No significance test or headline superiority claim is made from it.

## Remaining human actions

- Review the final branch and open a pull request from `Innovation-prototyping`; do not merge directly to `main` without review.
- Review the preregistration, the per-assay results, and the limitations before presenting the feature.
- Treat any wet-lab pilot as new prospective evidence. Do not describe the DMS-oracle simulation as a wet-lab result or imply clinical validity.

Predictions are computational hypotheses, not experimental findings.
