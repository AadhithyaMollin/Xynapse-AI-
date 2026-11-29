# Lab Loop environment tier — real-data resume

## R0 decision

**PASS — demo-grade.** The supplied processed tables include real frozen-model predictions and Tier-1 features for the PTEN and TP53 case-study proteins. Real labels for the recorded case-study assays are present in the local ProteinGym archive, whose SHA-256 matches the data-card checksum. PTEN's two assay label sets match the scored pool exactly. Membership and split evidence are readable.

**Claim-grade is not established yet.** Held-out assay labels and Tier-1 features are present with exact label-feature key intersections, but the supplied prediction table has case-study proteins only. Materialize the held-out outputs with the frozen inference models before evaluating; do not tune or alter the frozen models. Cross-assay statistical claims remain descriptive unless the preregistered held-out assay minimum is met.

The user-supplied processed path is `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/`. The raw source archives remain outside this repository. No raw data or model weights are to be staged or committed. The ESM-2 35M weight snapshot is cached locally, and the source hosts and Hugging Face hub returned successful repeated HEAD probes; exact records are in `ENV.md` and `NETWORK_PROBES.json`.

The previous Phase 0 Tier C note described a different checkout state, before the user supplied this real data root. Synthetic-only output is not an acceptable outcome under the resume contract. Synthetic fixtures must be isolated to tests and must not produce product, report, or headline outputs.

Predictions are computational hypotheses, not experimental findings.
