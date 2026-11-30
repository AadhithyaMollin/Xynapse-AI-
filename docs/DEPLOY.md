# Dashboard deployment

Predictions are computational hypotheses, not experimental findings.

## Run locally

From the repository root, install the declared dependencies and start Streamlit:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app/app.py
```

The first page accepts a UniProt accession. The Prediction Workspace and Lab Loop use that selected accession. The public repository includes the precomputed prediction tables for PTEN (`P60484`) and TP53 (`P04637`), plus the PTEN release. Other accessions require the inference model artifacts and ESM-2 weights; the app reports missing inputs rather than substituting demo predictions.

Pipeline-generated Tier-1 predictions for TP63 (`Q9H3D4`) and TP73 (`O15350`) are committed under `releases/generated_accessions/<accession>/`. These tables are separate from the quarantined TP63/TP73 release files and load without rerunning ESM inference.

The Lab Loop uses the repository's `processed/` data by default when its prediction and Tier-1 feature tables are present. Set `XYNAPSE_DATA_ROOT` only to use a different verified data root. The live DMS demonstration downloads its source archive from the HTTPS URL recorded in `docs/loop/DATA_INVENTORY.json` on first use, then verifies the recorded file size, archive SHA-256, and assay-member SHA-256 before use. If outbound access to that source is unavailable, the page displays the download/verification error.

The optional structure views fetch AlphaFold structures only when enabled. The interface otherwise reads local prediction and release files; no fabricated prediction fallback is used.

## Streamlit Community Cloud

1. Select repository `AadhithyaMollin/Xynapse-AI-`.
2. Select branch `Innovation-prototyping`.
3. Set the main file path to `app/app.py` and use `requirements.txt`.
4. In Advanced settings, select Python 3.12. Leave `XYNAPSE_DATA_ROOT` unset to use the repository's `processed/` tables. No Streamlit secrets are required.
5. Open the public app and verify the Choose protein page, PTEN Prediction Workspace, Lab Loop heatmaps, and py3Dmol view.
6. To verify the DMS demonstration, start it from the Lab Loop and allow the one-time verified download from `marks.hms.harvard.edu`.

The repository does not include ESM-2 pretrained weights or the raw ProteinGym archive. The DMS archive is fetched from its recorded source on demand. For an uncached accession, the app verifies and restores the frozen model files from the committed model bundle, then the pipeline may download ESM-2 weights from Hugging Face; this requires outbound network access and sufficient Cloud resources. Do not claim a Cloud deployment is verified until its build and runtime have been opened and checked.
