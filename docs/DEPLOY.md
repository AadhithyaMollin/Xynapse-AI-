# Dashboard deployment

Predictions are computational hypotheses, not experimental findings.

## Run locally from a fresh clone

1. Install Python 3.12 and clone the shared repository.
2. From the repository root, create and activate a virtual environment:
   ```sh
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```
3. Install the declared packages:
   ```sh
   python -m pip install -r requirements.txt
   ```
4. Start the single cached-Parquet dashboard (the only app entry point is `app/app.py`):
   ```sh
   streamlit run app/app.py
   ```
5. The app defaults to the checksum-verified BIO-2 PTEN release in `releases/BIO2_PTEN_v1/`, then offers local `data/processed/predictions.parquet` and the tracked PTEN/TP53 preview. The preview is explicitly marked `DEMO - NOT REAL`. To put a custom pipeline output first, set `XYNAPSE_DATA_DIR` to its output directory (containing `predictions.parquet`; adjacent `features_tier1.parquet` and `pipeline_summary.json` are loaded when present).
6. Use the single workspace tabs for Overview, Mutation explorer, BIO-2 PTEN evidence, BIO-1 assay and validation evidence, and full reports. The mutation download includes every available column; the table can reveal all fields. The optional 3D view may make a GET request only to AlphaFold DB when explicitly enabled.

The dashboard reads precomputed pipeline outputs; it does not train models inside Streamlit. The complete frozen model bundle is in the repository, but inference may require fetching the configured ESM-2 weights. All results are computational hypotheses, not experimental or clinical findings.

## Streamlit Community Cloud (steps only; not run here)

1. Publish the repository branch containing the dashboard and `demo_data/` bundle, then select that repository and branch in Streamlit Community Cloud.
2. Set the app entry point to `app/app.py`.
3. Use the repository's `requirements.txt` as the dependency file and select a Python runtime compatible with Python 3.12.
4. Leave `XYNAPSE_DATA_DIR` unset to use the committed BIO-2 PTEN release by default; set it only when the deployment environment provides a compatible custom `predictions.parquet` directory.
5. Confirm the BIO-2 release integrity status and computational disclaimer appear. The PTEN/TP53 preview is visibly marked `DEMO - NOT REAL`. Do not add raw datasets, secrets, caches, or unapproved model artifacts to the source repository; the narrow artifact allowlist is enforced by `scripts/pre_push_check.py`.
6. If the optional 3D view is enabled, permit outbound GET access only to `alphafold.ebi.ac.uk`; otherwise keep the view unavailable and use the cached demo PDB files.

Predictions are computational hypotheses, not experimental findings.
