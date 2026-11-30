# Lab Loop CLI

The CLI operates only on provenance-verified real prediction and Tier-1 feature Parquet files. It never loads labels unless you explicitly provide an assay-results CSV. Predictions are computational hypotheses, not experimental findings.

## Start a session

```sh
PYTHONPATH=src python -m xynapse.loop init \
  --pool "$XYNAPSE_DATA_ROOT/processed/lab_loop_pools/<assay-id>" \
  --protein <protein-id> --target stability --objective maximize \
  --state session.json
```

`--pool` may be a pool directory, `predictions.parquet`, or `features_tier1.parquet`. The adjacent `pipeline_summary.json` is verified by the loader. For a separate verified inventory record, pass `--provenance <path>`.

To start with an existing, user-supplied assay-results CSV, pass `--results <csv>`. Required CSV columns are `protein_id,position,wt,mut,value`; `assay_id` is optional. Invalid rows are shown with physical row numbers and prevent the session from being created unless `--allow-partial` is explicitly selected. Duplicate measurements for the same mutation are averaged and reported as warnings.

## Propose, measure, and update

```sh
PYTHONPATH=src python -m xynapse.loop propose --state session.json --k <batch-size> --out next_batch.csv
# Perform the experiment and write newly measured variants to results.csv.
PYTHONPATH=src python -m xynapse.loop ingest --state session.json --results results.csv
PYTHONPATH=src python -m xynapse.loop status --state session.json
```

The proposal CSV includes REAL origin, dataset identifiers, and the checksums of the verified pool and frozen model bundle. A proposal advances and records the round counter only when at least one candidate is returned. Each round uses the config seed base plus the zero-based round counter. `ingest` refuses invalid rows by default; `--allow-partial` accepts valid rows while retaining a complete printed report of invalid rows and duplicate warnings. A mutation already in the session cannot be ingested again; combine its replicate measurements in one upload so the validated loader averages them.

`status` verifies the state and pool, then reports the label count, adapter hyperparameters, direction inference state and interval, and a non-mutating preview of the next picks. `export --state session.json --out session-copy.json` copies a validated state file for transfer or backup.

## State safety

The state JSON records a schema version, config SHA-256, candidate-pool fingerprint (stable mutation keys plus exact target-anchor values), verified dataset identifiers/checksums, validated labeled history, proposal seeds, round counter, and self-checksum. Every command that consumes state re-loads the candidate pool through the provenance-enforcing loader and rejects changed config, pool contents, missing provenance, or tampering. If the pool moved with the real data directory, set `XYNAPSE_DATA_ROOT`; the state loader rebases the saved `processed/` suffix and still verifies the same candidate fingerprint and provenance.
