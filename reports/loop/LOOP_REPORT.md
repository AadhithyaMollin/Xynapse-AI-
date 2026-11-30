# Xynapse Lab Loop — held-out real-data report

## Summary

This report is generated from the committed real-data JSON artifacts. The primary metric is EF@B; the complete per-assay, per-strategy results and bootstrap intervals are below. Cross-assay comparisons are descriptive only at the available assay counts. The deliberately favorable zero-shot oracle-sign baseline uses the full assay orientation and is not available at deployment time; the comparison table reports the observed results without a superiority claim.

The DMS measurements are treated as a sealed simulated-lab oracle. This is an evaluation over measured database labels, not a wet-lab result. Predictions are computational hypotheses, not experimental findings.

## Registered evaluation and provenance

- Data origin: `REAL`.
- Split: `test`; preregistration commit: `8f166fd61ba7ac5a3ae624f1c39692975c76221f`.
- Episode count: 2520; seeds per assay/strategy/condition: 30.
- Frozen loop parameter SHA-256: `4c7ade110e184db31b40e9936616e86982d51e10b006f96bef41ad1d2a15991e`.
- Held-out test dataset IDs: `2MXD.pdb`, `GLPA_HUMAN_Elazar_2016`, `HHH_rd2_0090.pdb`, `IF1_ECOLI_Kelsic_2016`, `XX|run7_0974_0003.pdb`, `r11_80_TrROS_Hall.pdb`.
- Dev-tuning dataset IDs: `1H8K.pdb_R44S`, `2KVV.pdb`, `EEHEE_rd2_0770.pdb`, `LYAM1_HUMAN_Elazar_2016`, `NUD15_HUMAN_Suiter_2020`, `v2_2KIS.pdb`.

Exact checksums recorded by the held-out aggregate artifact:

| Dataset ID | SHA-256 |
|---|---|
| `2MXD.pdb:features_tier1.parquet` | `725b8e03c3b12baa71e9fb66935aead002d823a047c530cf2ebf1ce57e26d605` |
| `2MXD.pdb:model_artifact_manifest.json` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` |
| `2MXD.pdb:predictions.parquet` | `f0aacc52b772de253bf88e6dd4d1fe394856c65633d6a7bbacb3d4806783d18e` |
| `2MXD.pdb:processed:labels_ddg.parquet` | `19c7dfe3c2ac0d608209e4ca5e9c70936dc448cd3cf724288f0d0748d84af65f` |
| `GLPA_HUMAN_Elazar_2016:features_tier1.parquet` | `5d822bbc957bf410bacec600a91b00ee2a6ed2ec77f7656a06f2796fb9340e20` |
| `GLPA_HUMAN_Elazar_2016:model_artifact_manifest.json` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` |
| `GLPA_HUMAN_Elazar_2016:predictions.parquet` | `50813d896df7c1a2ecaf390b08863a1eebb75b54dcdfec52e09684530f313823` |
| `GLPA_HUMAN_Elazar_2016:processed:labels_function.parquet` | `c09f6d98281b4ce585a9673e4f3884bcf8eb4dbeb7968518ff135a94dd84392b` |
| `HHH_rd2_0090.pdb:features_tier1.parquet` | `8a6714db5980779b0fa9ad594fa5fd57d26677879948ce6319c05bec933cab40` |
| `HHH_rd2_0090.pdb:model_artifact_manifest.json` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` |
| `HHH_rd2_0090.pdb:predictions.parquet` | `130dfabe649a9a3f387afd497ef18c2dd9efec4d8240febdd4f8a2ddbac702f4` |
| `HHH_rd2_0090.pdb:processed:labels_ddg.parquet` | `19c7dfe3c2ac0d608209e4ca5e9c70936dc448cd3cf724288f0d0748d84af65f` |
| `IF1_ECOLI_Kelsic_2016:features_tier1.parquet` | `a0b91012afb77e5f34caff43ffe361f1e21f79ba4acd7c4b10a9f5034c95e7f7` |
| `IF1_ECOLI_Kelsic_2016:model_artifact_manifest.json` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` |
| `IF1_ECOLI_Kelsic_2016:predictions.parquet` | `a19b345c682de2f39d90935e7ea66673e23cec8cfcc2f8ee58f449ccf2652a45` |
| `IF1_ECOLI_Kelsic_2016:processed:labels_function.parquet` | `c09f6d98281b4ce585a9673e4f3884bcf8eb4dbeb7968518ff135a94dd84392b` |
| `XX|run7_0974_0003.pdb:features_tier1.parquet` | `7818b8894f1c1a91bfc90953506c45ec5745266de32c27f5ca962656d7389bc8` |
| `XX|run7_0974_0003.pdb:model_artifact_manifest.json` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` |
| `XX|run7_0974_0003.pdb:predictions.parquet` | `1eb1bf053eff6f8293e336dd5137cb8c320a6d32b7753133f7a4f821c0e5786d` |
| `XX|run7_0974_0003.pdb:processed:labels_ddg.parquet` | `19c7dfe3c2ac0d608209e4ca5e9c70936dc448cd3cf724288f0d0748d84af65f` |
| `r11_80_TrROS_Hall.pdb:features_tier1.parquet` | `dbfde4f2ea5855ff7e92548dffeea59877d467465e3c42cba55b318a48890acb` |
| `r11_80_TrROS_Hall.pdb:model_artifact_manifest.json` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` |
| `r11_80_TrROS_Hall.pdb:predictions.parquet` | `68af7866be5d34a70b24e7b1ccbe60e6016011116be8df0c7009a98ae0ee144f` |
| `r11_80_TrROS_Hall.pdb:processed:labels_ddg.parquet` | `19c7dfe3c2ac0d608209e4ca5e9c70936dc448cd3cf724288f0d0748d84af65f` |

Dev-tuning and calibration input checksums are recorded separately in `reports/loop/frozen_loop_params.json`; they are not the held-out test data listed above.

## Assay label and pool coverage

| Target | Assay | Scored | Labeled | Scored ∩ labeled | Scored-pool coverage | Label min / median / max |
|---|---|---:|---:|---:|---:|---:|
| Function | `GLPA_HUMAN_Elazar_2016` | 2850 | 245 | 245 | 8.596% | 0.004 / 0.502 / 1.000 |
| Function | `IF1_ECOLI_Kelsic_2016` | 1368 | 1367 | 1367 | 99.927% | 0.001 / 0.500 / 1.000 |
| Stability | `2MXD.pdb` | 1007 | 989 | 989 | 98.213% | -1.036 / 0.633 / 4.867 |
| Stability | `HHH_rd2_0090.pdb` | 817 | 772 | 772 | 94.492% | -1.755 / 0.402 / 4.188 |
| Stability | `XX|run7_0974_0003.pdb` | 893 | 842 | 842 | 94.289% | -1.116 / 0.269 / 2.834 |
| Stability | `r11_80_TrROS_Hall.pdb` | 931 | 922 | 922 | 99.033% | -1.199 / 0.015 / 1.939 |

Pool size is the intersection of scored and labeled substitutions; coverage is that intersection divided by the scored pool size. Label distributions are shown to make assay scale and range differences visible.

## Primary metric: EF@B

Per-assay means and seed-bootstrap intervals are reported for the as-is condition. The oracle-sign baseline is intentionally favorable because its orientation is computed with the full assay labels; it is a diagnostic upper-bound comparator, not an online strategy.

### Function

| Assay | Strategy | EF@B mean (bootstrap CI over seeds) |
|---|---|---:|
| `GLPA_HUMAN_Elazar_2016` | Adaptive full | 2.500 [2.500, 2.500] |
| `GLPA_HUMAN_Elazar_2016` | Adaptive greedy | 2.361 [2.361, 2.361] |
| `GLPA_HUMAN_Elazar_2016` | Adaptive UCB | 2.222 [2.222, 2.222] |
| `GLPA_HUMAN_Elazar_2016` | Max variance | 1.111 [1.111, 1.111] |
| `GLPA_HUMAN_Elazar_2016` | Random | 1.019 [0.926, 1.106] |
| `GLPA_HUMAN_Elazar_2016` | Zero-shot, project sign | 0.139 [0.139, 0.139] |
| `GLPA_HUMAN_Elazar_2016` | Zero-shot, oracle sign | 1.806 [1.806, 1.806] |
| `IF1_ECOLI_Kelsic_2016` | Adaptive full | 1.806 [1.806, 1.806] |
| `IF1_ECOLI_Kelsic_2016` | Adaptive greedy | 2.500 [2.500, 2.500] |
| `IF1_ECOLI_Kelsic_2016` | Adaptive UCB | 1.944 [1.944, 1.944] |
| `IF1_ECOLI_Kelsic_2016` | Max variance | 1.250 [1.250, 1.250] |
| `IF1_ECOLI_Kelsic_2016` | Random | 1.019 [0.875, 1.162] |
| `IF1_ECOLI_Kelsic_2016` | Zero-shot, project sign | 0.000 [0.000, 0.000] |
| `IF1_ECOLI_Kelsic_2016` | Zero-shot, oracle sign | 3.333 [3.333, 3.333] |

### Stability

| Assay | Strategy | EF@B mean (bootstrap CI over seeds) |
|---|---|---:|
| `2MXD.pdb` | Adaptive full | 5.972 [5.972, 5.972] |
| `2MXD.pdb` | Adaptive greedy | 5.417 [5.417, 5.417] |
| `2MXD.pdb` | Adaptive UCB | 5.694 [5.694, 5.694] |
| `2MXD.pdb` | Max variance | 2.778 [2.778, 2.778] |
| `2MXD.pdb` | Random | 0.949 [0.824, 1.097] |
| `2MXD.pdb` | Zero-shot, project sign | 6.944 [6.944, 6.944] |
| `2MXD.pdb` | Zero-shot, oracle sign | 6.944 [6.944, 6.944] |
| `HHH_rd2_0090.pdb` | Adaptive full | 5.556 [5.556, 5.556] |
| `HHH_rd2_0090.pdb` | Adaptive greedy | 5.139 [5.139, 5.139] |
| `HHH_rd2_0090.pdb` | Adaptive UCB | 5.556 [5.556, 5.556] |
| `HHH_rd2_0090.pdb` | Max variance | 1.944 [1.944, 1.944] |
| `HHH_rd2_0090.pdb` | Random | 1.028 [0.917, 1.134] |
| `HHH_rd2_0090.pdb` | Zero-shot, project sign | 6.944 [6.944, 6.944] |
| `HHH_rd2_0090.pdb` | Zero-shot, oracle sign | 6.944 [6.944, 6.944] |
| `XX|run7_0974_0003.pdb` | Adaptive full | 4.861 [4.861, 4.861] |
| `XX|run7_0974_0003.pdb` | Adaptive greedy | 5.139 [5.139, 5.139] |
| `XX|run7_0974_0003.pdb` | Adaptive UCB | 5.000 [5.000, 5.000] |
| `XX|run7_0974_0003.pdb` | Max variance | 3.194 [3.194, 3.194] |
| `XX|run7_0974_0003.pdb` | Random | 0.949 [0.847, 1.065] |
| `XX|run7_0974_0003.pdb` | Zero-shot, project sign | 5.694 [5.694, 5.694] |
| `XX|run7_0974_0003.pdb` | Zero-shot, oracle sign | 5.694 [5.694, 5.694] |
| `r11_80_TrROS_Hall.pdb` | Adaptive full | 4.444 [4.444, 4.444] |
| `r11_80_TrROS_Hall.pdb` | Adaptive greedy | 4.583 [4.583, 4.583] |
| `r11_80_TrROS_Hall.pdb` | Adaptive UCB | 4.444 [4.444, 4.444] |
| `r11_80_TrROS_Hall.pdb` | Max variance | 1.528 [1.528, 1.528] |
| `r11_80_TrROS_Hall.pdb` | Random | 1.065 [0.949, 1.181] |
| `r11_80_TrROS_Hall.pdb` | Zero-shot, project sign | 5.000 [5.000, 5.000] |
| `r11_80_TrROS_Hall.pdb` | Zero-shot, oracle sign | 5.000 [5.000, 5.000] |

### Across-assay comparisons

Win/tie/loss counts compare per-assay mean EF@B. They are descriptive only; the registered minimum for Wilcoxon inference is not met for either target.

| Target | Condition | Adaptive full vs random (W/T/L) | Adaptive full vs oracle-sign zero-shot (W/T/L) | Inference status |
|---|---|---:|---:|---|
| Function | `as_is` | 2/0/0 | 1/0/1 | descriptive only |
| Function | `sign_flipped` | 2/0/0 | 1/0/1 | descriptive only |
| Stability | `as_is` | 4/0/0 | 0/0/4 | descriptive only |
| Stability | `sign_flipped` | 4/0/0 | 0/0/4 | descriptive only |

### Sign-flipped condition

Adaptive full retains the same acquisition behavior when assay values and objective are sign-flipped. This is a mechanism check, not an additional independent real-data sample.

| Target | Assay | Adaptive full EF@B, as-is | Adaptive full EF@B, sign-flipped |
|---|---|---:|---:|
| Function | `GLPA_HUMAN_Elazar_2016` | 2.500 | 2.500 |
| Function | `IF1_ECOLI_Kelsic_2016` | 1.806 | 1.806 |
| Stability | `2MXD.pdb` | 5.972 | 5.972 |
| Stability | `HHH_rd2_0090.pdb` | 5.556 | 5.556 |
| Stability | `XX|run7_0974_0003.pdb` | 4.861 | 4.861 |
| Stability | `r11_80_TrROS_Hall.pdb` | 4.444 | 4.444 |

## Exploratory secondary metrics

These metrics are secondary and do not support the headline comparison. Values are means over the held-out per-seed episodes in the as-is condition. Direction correctness is computed only where the direction state is resolved.

| Target | Strategy | Discovery-curve AUC | Best-found percentile | Final unqueried Spearman | Direction correct rate | Empirical interval coverage |
|---|---|---:|---:|---:|---:|---:|
| Function | Adaptive full | 0.161 | 1.000 | 0.373 | — | 77.392 |
| Function | Adaptive greedy | 0.170 | 1.000 | 0.394 | — | 74.017 |
| Function | Adaptive UCB | 0.169 | 1.000 | 0.386 | — | 70.475 |
| Function | Max variance | 0.085 | 0.980 | 0.570 | 100.000 | 85.201 |
| Function | Random | 0.088 | 0.990 | 0.567 | 100.000 | 89.086 |
| Function | Zero-shot, project sign | 0.001 | 0.669 | -0.052 | — | 37.206 |
| Function | Zero-shot, oracle sign | 0.319 | 0.997 | 0.158 | — | 73.179 |
| Stability | Adaptive full | 0.390 | 1.000 | 0.381 | 100.000 | 77.816 |
| Stability | Adaptive greedy | 0.389 | 1.000 | 0.374 | 100.000 | 83.927 |
| Stability | Adaptive UCB | 0.385 | 1.000 | 0.325 | 100.000 | 81.245 |
| Stability | Max variance | 0.214 | 0.999 | 0.563 | 100.000 | 90.097 |
| Stability | Random | 0.080 | 0.988 | 0.617 | 100.000 | 92.544 |
| Stability | Zero-shot, project sign | 0.606 | 1.000 | 0.142 | 100.000 | 52.536 |
| Stability | Zero-shot, oracle sign | 0.606 | 1.000 | 0.142 | 100.000 | 52.536 |

## Calibration

The variance-inflation scalar was selected on dev episodes only. Held-out coverage is reported empirically; acquisition-biased labels invalidate split-conformal coverage guarantees, so these values are not a coverage guarantee.

| Target | Dev variance inflation | Dev coverage before | Dev coverage after | Held-out adaptive coverage |
|---|---:|---:|---:|---:|
| Function | 1.261 | 67.399% | 80.004% | 77.392% |
| Stability | 1.499 | 48.355% | 80.002% | 77.816% |

## Figures

The plotted trajectories use per-seed JSON episode records, with assay-equal weighting and bootstrap intervals across seeds.

![Function discovery curve, as is](figures/loop_discovery_function_as_is_real.png)
![Function discovery curve, sign flipped](figures/loop_discovery_function_sign_flipped_real.png)
![Function adapter rank correlation](figures/loop_spearman_function_real.png)
![Function direction inference](figures/loop_direction_function_real.png)
![Function empirical interval coverage](figures/loop_coverage_function_real.png)
![Stability discovery curve, as is](figures/loop_discovery_stability_as_is_real.png)
![Stability discovery curve, sign flipped](figures/loop_discovery_stability_sign_flipped_real.png)
![Stability adapter rank correlation](figures/loop_spearman_stability_real.png)
![Stability direction inference](figures/loop_direction_stability_real.png)
![Stability empirical interval coverage](figures/loop_coverage_stability_real.png)

## Limitations and interpretation

- The frozen zero-shot signal is modest; any improvement from a small assay primarily reflects adaptation to that assay's labels.
- DMS-oracle evaluations use measured database labels as simulated queries and are not wet-lab experiments.
- The frozen ESM-2 model inherits the repository's pre-training exposure caveat.
- Calibration is empirical under acquisition bias; no split-conformal guarantee is claimed.
- All existing repository limitations remain applicable. No clinical validity is claimed.

Predictions are computational hypotheses, not experimental findings.
