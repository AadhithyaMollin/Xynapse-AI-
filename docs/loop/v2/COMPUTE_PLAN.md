# V4 compute plan

This generated plan is for sizing only. It contains no EF, NEF, or other evaluation metric.
All timings and counts below are rendered from `reports/loop/v2/timing_v4.json` and verified inventories.

## Measured real-data timing

| Target | Episodes by strategy, seconds | Meta-fit seconds | Training assays in meta-fit |
|---|---:|---:|---:|
| stability | v2_full=0.027, v2_ucb=0.018, v2_no_position=0.020, v2_no_meta=0.041, v2_no_mixture=0.024 | 5.600 | 49 |
| function | v2_full=0.616, v2_ucb=0.417, v2_no_position=0.180, v2_no_meta=0.619, v2_no_mixture=0.602 | 1.329 | 25 |

The stability timing assay is selected closest to the target-specific median intersection size; the function timing assay is the target-specific largest pool. The fitting runs used real training labels only, excluded the timing assay protein and cluster, and saved no fitted prior. The stability fit converged under the configured EM cap.

## Grouped split and workload

| Target | Assays | Clusters | D assays | C assays |
|---|---:|---:|---:|---:|
| stability | 52 | 40 | 20 | 32 |
| function | 26 | 25 | 7 | 19 |

Chosen seeds: dev=10, confirmatory=10 (minimum permitted). Planned episode blocks: D=2700, C=6528, exploratory E=276, total=9504.
Worker cap: 8 (logical CPU count minus two). Atomic provenance-validated checkpoint after each episode block; estimated lost work per interrupted block is at most 1.239s under the measured bound and safety factor.
Conservative estimated total wall time including meta-fit allowance and safety factors: 2495.7s (41.6min), below the three-hour limit.

## Family sizing status

No verified transfer pair is available. TP63/TP73 remain quarantined under R19, so transfer and family performance runs are not included in this compute estimate; do not treat the mechanics fixtures as family validation.

Timing artifact SHA-256: `cfa4621202da6aed7c539bc74009ea54642d095b5fd4a7e687761f44f8e4a7b9`.
Dataset checksums: `{"processed/features_tier1.parquet": "35304ff669593fde16983dcc62cec11e86bfaa844346f1f366184c945f7b3fb2", "processed/labels_ddg.parquet": "19c7dfe3c2ac0d608209e4ca5e9c70936dc448cd3cf724288f0d0748d84af65f", "processed/labels_function.parquet": "c09f6d98281b4ce585a9673e4f3884bcf8eb4dbeb7968518ff135a94dd84392b"}`.
