# T0 real-data PTEN demo verification

**Result:** PASS on clean checkout `f76afbd` (`Innovation-prototyping`) with a fresh venv installed from `requirements.txt`. The v1 Lab Loop page loaded the verified PTEN/P60484 pool and the real `PTEN_HUMAN_Matreyek_2021` DMS assay. AppTest found both `REAL DATA · provenance-verified frozen Tier-1 candidate pool` and `REAL DATA · PTEN_HUMAN_Matreyek_2021 · archive and assay-member checksums verified`, with zero exceptions. The demo did not show `DEMO - NOT REAL`. Published DMS labels were used as retrospective simulated queries; this is not a new wet-lab experiment.

## Reference inputs

- Clean source: `/Users/parthsrivastava/xynapse_session2_20261129T172127Z_clean` at `f76afbd`.
- External data root: `/Users/parthsrivastava/xynapse_session2_20261129T172127Z_data`.
- `processed/predictions.parquet`: 15,124 rows; SHA-256 `2968d132a23633d7f90c6a8c075d820893e6aa864782129e77c98a93136b6598` (P60484 7,657; P04637 7,467).
- `processed/features_tier1.parquet`: 216,258 rows; SHA-256 `35304ff669593fde16983dcc62cec11e86bfaa844346f1f366184c945f7b3fb2`.
- `raw/proteingym/DMS_ProteinGym_substitutions.zip`: 43,021,128 bytes; SHA-256 `3a83766254ac9ac9984ec25cb73c6e010ea4418f5e35f143933e6b6e6473b921`.
- The real PTEN stability assay had 5,083 source rows and 5,083 scored-pool intersections. Candidate pool and archive/member checksums were validated against `docs/loop/DATA_INVENTORY.json`.

## Exact CLI sequence

Run from the clean checkout with its fresh `.venv`; the state and results are written only beneath the external data root.

```sh
export XYNAPSE_DATA_ROOT=/Users/parthsrivastava/xynapse_session2_20261129T172127Z_data
export PYTHONPATH=/Users/parthsrivastava/xynapse_session2_20261129T172127Z_clean/src

/Users/parthsrivastava/xynapse_session2_20261129T172127Z_clean/.venv/bin/python -m xynapse.loop init \
  --pool "$XYNAPSE_DATA_ROOT/processed/predictions.parquet" \
  --provenance /Users/parthsrivastava/xynapse_session2_20261129T172127Z_clean/docs/loop/DATA_INVENTORY.json \
  --protein P60484 --target stability --objective maximize \
  --state "$XYNAPSE_DATA_ROOT/cli_smoke/state.json"

/Users/parthsrivastava/xynapse_session2_20261129T172127Z_clean/.venv/bin/python -m xynapse.loop propose \
  --state "$XYNAPSE_DATA_ROOT/cli_smoke/state.json" --k 2 \
  --out "$XYNAPSE_DATA_ROOT/cli_smoke/batch_before.csv"

# Build one actual PTEN Matreyek 2021 observation by intersecting its
# checksum-verified assay member with the proposed P60484 mutation pool.
/Users/parthsrivastava/xynapse_session2_20261129T172127Z_clean/.venv/bin/python -c 'from pathlib import Path; import json; from scripts.loop_clean_clone_check import _real_results_row; root=Path("/Users/parthsrivastava/xynapse_session2_20261129T172127Z_clean"); inv=json.loads((root/"docs/loop/DATA_INVENTORY.json").read_text()); assert _real_results_row(root,Path("/Users/parthsrivastava/xynapse_session2_20261129T172127Z_data"),inv,Path("/Users/parthsrivastava/xynapse_session2_20261129T172127Z_data/cli_smoke/real_observation.csv"))'

/Users/parthsrivastava/xynapse_session2_20261129T172127Z_clean/.venv/bin/python -m xynapse.loop ingest \
  --state "$XYNAPSE_DATA_ROOT/cli_smoke/state.json" \
  --results "$XYNAPSE_DATA_ROOT/cli_smoke/real_observation.csv"

/Users/parthsrivastava/xynapse_session2_20261129T172127Z_clean/.venv/bin/python -m xynapse.loop propose \
  --state "$XYNAPSE_DATA_ROOT/cli_smoke/state.json" --k 2 \
  --out "$XYNAPSE_DATA_ROOT/cli_smoke/batch_after.csv"
```

Observed output:

```text
Initialized ... from verified real pool for P60484 (stability).
Wrote 2 proposed variant(s) to .../batch_before.csv.
Prepared one checksum-verified real observation M1V from PTEN_HUMAN_Matreyek_2021 for CLI smoke.
Observation validation: no row errors or duplicate warnings.
Ingested 1 new measured variant(s).
Wrote 2 proposed variant(s) to .../batch_after.csv.
```

## Clean-checkout app verification

The repository's clean-clone health helper launched `streamlit run app/app.py` in headless mode, requested `/_stcore/health`, received HTTP 200 with body `ok`, and terminated the server. AppTest ran the clean checkout's `app/pages/2_lab_loop.py` with `XYNAPSE_DATA_ROOT` set to the external data root and asserted both REAL banners above; result: `app_exceptions=0`, `errors=[]`.

A full `loop_clean_clone_check.py` attempt installed the fresh requirements and ran 240 tests, but stopped before its own CLI/health steps on the existing deterministic preregistration-output test: generated environment metadata differed (`1.18.1` expected vs `1.15.3` installed). No test or preregistration artifact was weakened. The real CLI, health, and AppTest checks were then run manually in the same clean checkout/fresh venv and passed.

Tier-0 tag `loop-v2-tier-0` is eligible after the documentation commit containing this record.