# p53-family leakage and freshness inventory

Generated from verified repository pool/label metadata and the family release inventory. TP63/TP73 release-derived pairwise identities are not reported because their sequences are quarantined under R19.

## Membership and sequence identity

- Training cohort: 78 assays; protein-set SHA-256 `0e94f90e03bd8d6d4a5aba7fd7918748aa66895a14a9f377f0decdb504fdbd97`; sequence-set SHA-256 `f301fca44adf935c7a3b6a969082abb94d45eda876ae36ecdd2ab0fc14c06858`.
- Meta-prior exclusions required for any family experiment: `P04637, P60484, TP63, TP73`. Training-ID overlap: `[]`.
- TP53 (`P04637`, accession `P04637`): not in training cohort; cluster ID not provided; compared to 78 available training sequences. Maximum global identity is 0.509091 against `1LP1.pdb` (cluster `2KZJ.pdb`), alignment coverage 0.139949. Method: Gotoh global alignment using repo BLOSUM62; identity is identical aligned residue pairs / all non-gap aligned residue pairs.
- TP63 and TP73: training-ID membership is false; cluster IDs are not provided. Pairwise identity was not computed/reported because their release sequences have no source-verifiable provenance and are quarantined.
- PTEN (`P60484`) is not a p53-family member and is excluded from the deployment prior; its cluster ID is not provided for the case-study assay.

## Evidence hashes

- `docs/loop/DATA_INVENTORY.json`: `dda5e0628255e23b238b65f98f9defd104820fb494140a707b39eef3b40c5a2c`.
- `docs/loop/v2/DATA_INVENTORY_V2.json`: `0447649df369670dd8125fa755d23b6c0faef18e9d28e875e50f2002ff359db9`.
- `data_origin`: `REAL`; TP53 is a previously seen exploratory case study under R13.

Predictions are computational hypotheses, not experimental findings.
