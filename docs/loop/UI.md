# Lab Loop dashboard

The existing dashboard keeps its five established tabs. Streamlit's multipage navigation exposes **Lab Loop** as a separate page. It reads the real processed prediction and Tier-1 feature tables only through the provenance-enforcing loader. The default protein is PTEN (`P60484`); the selected DMS assay is verified against both the source archive and the assay member checksum recorded in `docs/loop/DATA_INVENTORY.json`.

## Launch

```sh
XYNAPSE_DATA_ROOT=/absolute/path/to/data streamlit run app/app.py
```

The data root must contain the verified `processed/` tables and the recorded raw ProteinGym archive. If the data root is absent, the Lab Loop page reports that real data is unavailable; it does not show example curves or fallback predictions. The existing dashboard's `DEMO - NOT REAL` labeling is unchanged.

## Bring your own assay

Start a real-pool session, select the objective that matches the experiment, and upload a CSV with `protein_id,position,wt,mut,value` columns. Review the row-level validation report before ingesting. Invalid rows are refused by default; the explicit partial-ingestion checkbox still displays every invalid row. The proposed batch CSV and resumable state JSON include `data_origin`, dataset identifiers, and verified SHA-256 checksums. State files are bound to the frozen config and verified candidate pool; on another machine set `XYNAPSE_DATA_ROOT` before loading the state.

## Live DMS-oracle demonstration

The live demonstration uses the recorded real DMS assay as a sealed label source. The adaptive selector sees only the current queried history; after each proposal, the selected assay values are ingested as if they had just been measured. The random and zero-shot-naive trajectories are counterfactual comparisons over the same scored-and-labeled intersection. The display carries a REAL-data badge and dataset checksums. This is a simulated query loop over measured database labels, not a wet-lab experiment.

The benchmark panel reads `reports/loop/aggregated.json` only. It shows no placeholder curve when the real benchmark JSON is absent. Cross-assay conclusions follow the descriptive-only label in the JSON. Predictions are computational hypotheses, not experimental findings.
