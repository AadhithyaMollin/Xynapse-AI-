# V2 Diagnosis: H1 Cold-Start Tax

This report is generated from `reports/loop/v2/diagnosis_v2.json`; it reads saved v1 episodes and verified real label/feature tables only. No v1 evaluation was rerun and no v1 artifact was changed. Because the v1 held-out assays were already examined, this diagnosis is exploratory and is not confirmatory v2 evidence.

**Verdict: H1 supported.**

## Predeclared rule

The rule is evaluated by macro-averaging per-assay seed means. H1 is supported only when both the first-block adaptive hit rate is lower than the later-block rate and the mean oracle-sign EF gap decreases when the first block is removed. H1 is not supported only when neither condition holds; all other cases are mixed. The metric definitions and the rule are stored in the JSON artifact.

## Summary

| Quantity | Value |
|---|---:|
| Stability assays | 4 |
| adaptive_full first-block hit rate | 0.145833 |
| adaptive_full later-block hit rate | 0.595833 |
| Oracle-sign EF gap reduction attributed to first block | 1.229167 |

## Per-assay round-zero and baseline summary

The baseline first-block EF is calculated from the saved first batch and the verified scored∩labelled pool. Values are reported per assay; strategy selection and labels were not recomputed by rerunning the simulator.

| Target | Assay | Strategy | First-block hit rate | Later-block hit rate | Baseline first-block EF |
|---|---|---|---:|---:|---:|
| function | IF1_ECOLI_Kelsic_2016 | adaptive_full | 0.166667 | 0.183333 | 1.666667 |
| function | IF1_ECOLI_Kelsic_2016 | adaptive_greedy | 0.166667 | 0.266667 | 1.666667 |
| function | IF1_ECOLI_Kelsic_2016 | zeroshot_oracle_sign | 0.750000 | 0.250000 | 7.500000 |
| function | IF1_ECOLI_Kelsic_2016 | zeroshot_naive_sign | 0.000000 | 0.000000 | 0.000000 |
| function | GLPA_HUMAN_Elazar_2016 | adaptive_full | 0.083333 | 0.283333 | 0.833333 |
| function | GLPA_HUMAN_Elazar_2016 | adaptive_greedy | 0.083333 | 0.266667 | 0.833333 |
| function | GLPA_HUMAN_Elazar_2016 | zeroshot_oracle_sign | 0.416667 | 0.133333 | 4.166667 |
| function | GLPA_HUMAN_Elazar_2016 | zeroshot_naive_sign | 0.000000 | 0.016667 | 0.000000 |
| stability | HHH_rd2_0090.pdb | adaptive_full | 0.166667 | 0.633333 | 1.666667 |
| stability | HHH_rd2_0090.pdb | adaptive_greedy | 0.166667 | 0.583333 | 1.666667 |
| stability | HHH_rd2_0090.pdb | zeroshot_oracle_sign | 0.916667 | 0.650000 | 9.166667 |
| stability | HHH_rd2_0090.pdb | zeroshot_naive_sign | 0.916667 | 0.650000 | 9.166667 |
| stability | 2MXD.pdb | adaptive_full | 0.166667 | 0.683333 | 1.666667 |
| stability | 2MXD.pdb | adaptive_greedy | 0.166667 | 0.616667 | 1.666667 |
| stability | 2MXD.pdb | zeroshot_oracle_sign | 0.916667 | 0.650000 | 9.166667 |
| stability | 2MXD.pdb | zeroshot_naive_sign | 0.916667 | 0.650000 | 9.166667 |
| stability | XX|run7_0974_0003.pdb | adaptive_full | 0.166667 | 0.550000 | 1.666667 |
| stability | XX|run7_0974_0003.pdb | adaptive_greedy | 0.166667 | 0.583333 | 1.666667 |
| stability | XX|run7_0974_0003.pdb | zeroshot_oracle_sign | 0.833333 | 0.516667 | 8.333333 |
| stability | XX|run7_0974_0003.pdb | zeroshot_naive_sign | 0.833333 | 0.516667 | 8.333333 |
| stability | r11_80_TrROS_Hall.pdb | adaptive_full | 0.083333 | 0.516667 | 0.833333 |
| stability | r11_80_TrROS_Hall.pdb | adaptive_greedy | 0.083333 | 0.533333 | 0.833333 |
| stability | r11_80_TrROS_Hall.pdb | zeroshot_oracle_sign | 0.750000 | 0.450000 | 7.500000 |
| stability | r11_80_TrROS_Hall.pdb | zeroshot_naive_sign | 0.750000 | 0.450000 | 7.500000 |

## Stability oracle-sign gap with and without the first block

The gap is `zeroshot_oracle_sign EF - adaptive EF`. The tail calculation uses only the later saved batches and normalizes by their own query count; the attributed first-block reduction is the full-budget gap minus that tail gap.

| Assay | Strategy | Full-budget EF gap | Later-block-only EF gap | Gap reduction attributed to first block | Fraction of full gap reduced |
|---|---|---:|---:|---:|---:|
| HHH_rd2_0090.pdb | adaptive_full | 1.388889 | 0.166667 | 1.222222 | 0.880000 |
| HHH_rd2_0090.pdb | adaptive_greedy | 1.805556 | 0.666667 | 1.138889 | 0.630769 |
| 2MXD.pdb | adaptive_full | 0.972222 | -0.333333 | 1.305556 | 1.342857 |
| 2MXD.pdb | adaptive_greedy | 1.527778 | 0.333333 | 1.194444 | 0.781818 |
| XX|run7_0974_0003.pdb | adaptive_full | 0.833333 | -0.333333 | 1.166667 | 1.400000 |
| XX|run7_0974_0003.pdb | adaptive_greedy | 0.555556 | -0.666667 | 1.222222 | 2.200000 |
| r11_80_TrROS_Hall.pdb | adaptive_full | 0.555556 | -0.666667 | 1.222222 | 2.200000 |
| r11_80_TrROS_Hall.pdb | adaptive_greedy | 0.416667 | -0.833333 | 1.250000 | 3.000000 |

## Integrity checks and provenance

The script checked the saved pool counts, every queried key, every round hit count, and the scored∩labelled join for all 720 selected episode files. The source episode manifest SHA-256 is `1bb7c563f7bb8357ebc114869b94f26c81fc03eb1f6ca13063bf94b6b53e6cba`. Dataset checksums and the complete per-episode source checksum list are in the JSON artifact.

Predictions are computational hypotheses, not experimental findings.
