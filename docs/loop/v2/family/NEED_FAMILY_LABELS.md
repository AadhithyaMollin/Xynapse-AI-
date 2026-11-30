# TP63 and TP73 labels required for family evaluation

TP63 and TP73 are LT-C for verified evaluation: no source-documented continuous per-variant assay values were found, and the candidate positional annotations are not verified damaging-class labels. The release is quarantined under R19, so no TP63/TP73 result or transfer claim is permitted.

To unlock FAM-LT-A and paralog transfer, provide for each target:

- a continuous per-variant assay file with a documented assay source, value column, protein/accession/isoform, and numbering convention;
- a README/manifest/checksum (or repo data card) that authenticates every file and the exact sequence/pool pipeline;
- a verified scored pool with the frozen model-bundle SHA-256, exact Tier-1 schema, complete single-substitution coverage or an explained deficit, unique mutation keys, and WT matches at every labelled position;
- enough metadata to distinguish assay labels from predictions and to establish target freshness against the training cohort.

A verified categorical damaging-class annotation with provenance and label semantics could unlock LT-B, but the current `*_BIO2_annotations.parquet` schemas contain positional annotation metadata and do not establish a damaging class. TP53 is already seen and remains exploratory/source-only; it cannot become a fresh FAM-LT-A target. The PTEN/TP53 negative control is separately available from repository case-study labels and is not a p53-family result.

Predictions are computational hypotheses, not experimental findings.
