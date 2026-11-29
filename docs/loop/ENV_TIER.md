# Lab Loop environment tier

**Selected tier: C — synthetic-only implementation and benchmark; real-data run pending.**

Verified basis: no `data/` or `data/processed/` directory is present, so there is no local scored-feature/prediction pool intersectable with oracle assay labels. The tracked `demo_data/predictions.parquet` is explicitly marked `DEMO - NOT REAL` and is prohibited as a benchmark input. A documented ProteinGym page HEAD request timed out, so this environment did not verify a fetch route for the exact source labels. ESM-2 35M weights are present in the local Hugging Face cache, but cached weights alone do not provide verified real assay labels or feature pools.

Accordingly, any loop simulator/report/UI produced here must carry `data_origin: "SYNTHETIC"` and visible synthetic labeling. No synthetic result may be presented as a headline real-data claim. A future real run must follow only the data-card source URLs/checksums, build pools from pipeline-scored variants intersected with labels, preregister dev/test assignments before looking at test labels, and preserve the demo exclusion.

Predictions are computational hypotheses, not experimental findings.
