# Verified real-data inventory (R0)

Gate status: REAL-DATA PASS. Frozen-model candidate pools for all preregistered held-out assays are now materialized from verified Tier-1 features. Function cross-assay results remain descriptive under the registered assay-count rule; use DATA_INVENTORY.json for current inventory status and exact checksums.

User-supplied data root: /Users/parthsrivastava/Developer/xynapse-ai/data
The raw research files stay in the supplied data root and are not copied into this repository. All paths, hashes, row counts, overlaps, and schema details below are rendered from DATA_INVENTORY.json.

## Supplied processed directory listing

.DS_Store, .gitkeep, external_clinvar.parquet, features_tier1.parquet, labels_ddg.parquet, labels_function.parquet, mut_esm.parquet, mut_features.parquet, pos_evolution.parquet, pos_function.parquet, pos_structure .parquet, pos_structure.parquet, predictions.parquet, proteins.parquet, train_ddg.parquet, train_function.parquet

## Processed table inventory

| File | SHA-256 | Rows | Protein rows | Source |
|---|---|---:|---|---|
| features_tier1.parquet | 35304ff669593fde16983dcc62cec11e86bfaa844346f1f366184c945f7b3fb2 | 216258 | 1GB4.pdb_A27K: 1083, 1H8K.pdb_R44S: 1064, 1LP1.pdb: 1045, 1QCV.pdb: 988, 1W4E.pdb: 836, 2B88.pdb_pross4: 1026, 2EXD.pdb_V23S: 1102, 2EXD.pdb_V54A: 1102, 2K57.pdb: 988, 2KVV.pdb: 1159, 2KZJ.pdb: 950, 2LUM.pdb: 1064, 2M5A.pdb: 1102, 2M5A.pdb_pross9: 1102, 2MI6.pdb: 1045, 2MKX.pdb: 893, 2MLB.pdb_I5K: 1368, 2MXD.pdb: 1007, 2N35.pdb_V39D: 912, 2PDD.pdb: 817, 2PFU.pdb: 1368, 2PTL.pdb_L38S: 1178, 2ZW1.pdb_Y34A: 1083, 3ZGK.pdb: 1311, 4HCK.pdb: 1121, 5KPH.pdb: 1311, 5VWE.pdb: 1026, A0A1I9GEU1_NEIME_Kennouche_2019: 3059, ADRB2_HUMAN_Jones_2020: 7847, AICDA_HUMAN_Gajula_2014_3cycles: 3762, B2L11_HUMAN_Dutta_2010_binding-Mcl-1: 3762, CALM1_HUMAN_Weile_2017: 2831, CASP3_HUMAN_Roychowdhury_2020: 4902, CCDB_ECOLI_Tripathi_2016: 1919, DYR_ECOLI_Nguyen_2023: 3021, EA|run1_0153_0005.pdb: 893, EA|run3_0525_0006.pdb: 893, EA|run3_1140_0005.pdb: 893, EEHEE_rd2_0770.pdb: 779, EEHEE_rd3_0809.pdb: 817, EHEE_rd2_0251.pdb: 760, EHEE_rd4_0840.pdb: 760, F7YBW8_MESOW_Ding_2023: 1767, GCN4_YEAST_Staller_2018: 5339, GG|run3_0687_0004.pdb: 893, GLPA_HUMAN_Elazar_2016: 2850, HEEH_KT_rd6_0015.pdb: 817, HEEH_KT_rd6_0403.pdb: 817, HEEH_KT_rd6_0595.pdb: 817, HEEH_KT_rd6_1930.pdb: 817, HEEH_KT_rd6_2371.pdb: 817, HEEH_KT_rd6_2853.pdb: 817, HEEH_KT_rd6_3636.pdb: 817, HEEH_rd3_0055.pdb: 817, HHH_rd1_0244.pdb: 817, HHH_rd2_0090.pdb: 817, HHH_rd4_0017.pdb: 817, HHH_rd4_0019.pdb: 817, HHH_rd4_0122.pdb: 817, IF1_ECOLI_Kelsic_2016: 1368, KCNJ2_MOUSE_Coyote-Maestas_2022_function: 8132, KKA2_KLEPN_Melnikov_2014: 5016, LYAM1_HUMAN_Elazar_2016: 7068, MET_HUMAN_Estevam_2023: 5453, MK01_HUMAN_Brenan_2016: 6840, NUD15_HUMAN_Suiter_2020: 3116, OTC_HUMAN_Lo_2023: 6726, P04637: 7467, P60484: 7657, P84126_THETH_Chan_2017: 4826, PAI1_HUMAN_Huttinger_2021: 7638, PHOT_CHLRE_Chen_2023: 2242, PRKN_HUMAN_Clausen_2023: 8835, Q6WV12_9MAXI_Somermeyer_2022: 4218, RASK_HUMAN_Weng_2022_binding-DARPin_K55: 3572, REV_HV1H2_Fernandes_2016: 2204, RPC1_LAMBD_Li_2019_high-expression: 4503, SERC_HUMAN_Xie_2023: 7030, TADBP_HUMAN_Bolognesi_2019: 7866, TRPC_THEMA_Chan_2017: 4788, XX|run6_1081_0004.pdb: 893, XX|run7_0974_0003.pdb: 893, r11_541_TrROS_Hall.pdb: 931, r11_80_TrROS_Hall.pdb: 931, r15_464_TrROS_Hall.pdb: 1140, r3_211_TrROS_Hall.pdb: 969, r6_859_TrROS_Hall.pdb: 1064, r6_869_TrROS_Hall.pdb: 1064, r9_340_TrROS_Hall.pdb: 1311, v2_2KIS.pdb: 1083, v2_2LLW.pdb: 988, v2_6CQ7.pdb: 1007 | Local Tier-1 feature output; feature digest matches the frozen model metadata. |
| labels_ddg.parquet | 19c7dfe3c2ac0d608209e4ca5e9c70936dc448cd3cf724288f0d0748d84af65f | 52801 | 1GB4.pdb_A27K: 1069, 1H8K.pdb_R44S: 1010, 1LP1.pdb: 1038, 1QCV.pdb: 795, 1W4E.pdb: 784, 2B88.pdb_pross4: 963, 2EXD.pdb_V23S: 1083, 2EXD.pdb_V54A: 1076, 2K57.pdb: 631, 2KVV.pdb: 1027, 2KZJ.pdb: 926, 2LUM.pdb: 948, 2M5A.pdb: 1041, 2M5A.pdb_pross9: 1032, 2MI6.pdb: 1019, 2MKX.pdb: 434, 2MLB.pdb_I5K: 1325, 2MXD.pdb: 989, 2N35.pdb_V39D: 644, 2PDD.pdb: 709, 2PFU.pdb: 1179, 2PTL.pdb_L38S: 1169, 2ZW1.pdb_Y34A: 1052, 3ZGK.pdb: 1304, 4HCK.pdb: 1038, 5KPH.pdb: 1274, 5VWE.pdb: 980, EA|run1_0153_0005.pdb: 878, EA|run3_0525_0006.pdb: 857, EA|run3_1140_0005.pdb: 888, EEHEE_rd2_0770.pdb: 745, EEHEE_rd3_0809.pdb: 686, EHEE_rd2_0251.pdb: 684, EHEE_rd4_0840.pdb: 681, GG|run3_0687_0004.pdb: 882, HEEH_KT_rd6_0015.pdb: 749, HEEH_KT_rd6_0403.pdb: 778, HEEH_KT_rd6_0595.pdb: 753, HEEH_KT_rd6_1930.pdb: 789, HEEH_KT_rd6_2371.pdb: 782, HEEH_KT_rd6_2853.pdb: 769, HEEH_KT_rd6_3636.pdb: 786, HEEH_rd3_0055.pdb: 792, HHH_rd1_0244.pdb: 760, HHH_rd2_0090.pdb: 772, HHH_rd4_0017.pdb: 307, HHH_rd4_0019.pdb: 162, HHH_rd4_0122.pdb: 283, XX|run6_1081_0004.pdb: 873, XX|run7_0974_0003.pdb: 842, r11_541_TrROS_Hall.pdb: 929, r11_80_TrROS_Hall.pdb: 922, r15_464_TrROS_Hall.pdb: 1131, r3_211_TrROS_Hall.pdb: 935, r6_859_TrROS_Hall.pdb: 1051, r6_869_TrROS_Hall.pdb: 1039, r9_340_TrROS_Hall.pdb: 1304, v2_2KIS.pdb: 1083, v2_2LLW.pdb: 961, v2_6CQ7.pdb: 409 | Local processed Mega-scale labels; source URL and raw checksums are recorded in docs/data_cards/megascale.md. |
| labels_function.parquet | c09f6d98281b4ce585a9673e4f3884bcf8eb4dbeb7968518ff135a94dd84392b | 76777 | A0A1I9GEU1_NEIME_Kennouche_2019: 922, ADRB2_HUMAN_Jones_2020: 7800, AICDA_HUMAN_Gajula_2014_3cycles: 209, B2L11_HUMAN_Dutta_2010_binding-Mcl-1: 170, CALM1_HUMAN_Weile_2017: 1813, CASP3_HUMAN_Roychowdhury_2020: 1567, CCDB_ECOLI_Tripathi_2016: 1663, DYR_ECOLI_Nguyen_2023: 2916, F7YBW8_MESOW_Ding_2023: 80, GCN4_YEAST_Staller_2018: 33, GLPA_HUMAN_Elazar_2016: 245, IF1_ECOLI_Kelsic_2016: 1367, KCNJ2_MOUSE_Coyote-Maestas_2022_function: 6963, KKA2_KLEPN_Melnikov_2014: 4960, LYAM1_HUMAN_Elazar_2016: 359, MET_HUMAN_Estevam_2023: 5393, MK01_HUMAN_Brenan_2016: 6809, NUD15_HUMAN_Suiter_2020: 2844, OTC_HUMAN_Lo_2023: 1570, P84126_THETH_Chan_2017: 1519, PAI1_HUMAN_Huttinger_2021: 5345, PHOT_CHLRE_Chen_2023: 2122, PRKN_HUMAN_Clausen_2023: 8756, Q6WV12_9MAXI_Somermeyer_2022: 1141, RASK_HUMAN_Weng_2022_binding-DARPin_K55: 3084, REV_HV1H2_Fernandes_2016: 2147, RPC1_LAMBD_Li_2019_high-expression: 351, SERC_HUMAN_Xie_2023: 1914, TADBP_HUMAN_Bolognesi_2019: 1196, TRPC_THEMA_Chan_2017: 1519 | Local processed ProteinGym labels; source URL and raw checksums are recorded in docs/data_cards/proteingym.md. |
| predictions.parquet | 2968d132a23633d7f90c6a8c075d820893e6aa864782129e77c98a93136b6598 | 15124 | P04637: 7467, P60484: 7657 | Local frozen-model prediction output; summary is reports/tables/phase_09_prediction_summary.json. |
| proteins.parquet | d76d5fe18d6a6ca2d27abfbefb16fe9fd13516461d6aeff1225002526b431bf9 | 2 | P04637: 1, P60484: 1 | Local case-study sequence metadata. |

## Observed schemas and dtypes

### predictions.parquet

confidence: object, ddg_confidence: object, ddg_pred: float64, esm_model: object, evidence_text: object, mechanism_flags: object, mut: object, p_impact: float64, position: int64, protein_id: object, rank_class: object, tier: object, wt: object

### features_tier1.parquet

blosum62: float64, d_charge: int64, d_hydropathy: float64, d_volume: float64, esm_llr: float64, esm_mut_logp: float64, esm_pos_mean_llr: float64, esm_pos_min_llr: float64, esm_wt_logp: float64, mut: object, position: int64, protein_id: object, rel_position: float64, wt: object

### labels_function.parquet

assay_id: object, cluster_id: object, label: int64, mut: object, phenotype: object, position: int64, protein_id: object, score_norm: float64, score_raw: float64, source: object, split_id: object, wt: object

### labels_ddg.parquet

cluster_id: object, ddg: float64, deltaG_95CI: float64, domain_name: object, mut: object, n_obs: int64, position: int64, protein_id: object, source: object, split_id: object, wt: object

### proteins.parquet

length: int64, mean_plddt: float64, protein_id: object, protein_name: object, sequence: object, structure_source: object, uniprot_id: object

## Recorded PTEN/TP53 case-study assays

Assay files are members of the checksum-verified ProteinGym archive. Each member checksum below is over the uncompressed CSV bytes; archive-level provenance is also listed.

| Protein | Target | Assay ID | Archive member SHA-256 | Rows | Scored rows | Label keys in pool | Label keys unmatched | Labeled-key coverage | Pool coverage |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| P04637 | function | P53_HUMAN_Giacomelli_2018_Null_Etoposide | 4c7a24d5f9bf80f8e10afa9b0edb23f1301c497d1d2d096307f813a8ca7d3e0d | 7467 | 7467 | 7448 | 19 | 0.997455 | 0.997455 |
| P04637 | function | P53_HUMAN_Giacomelli_2018_Null_Nutlin | cb68559e515c44aa3ba42a56085c011c739d41b83e1fd815c0a8b4d2cd0a0f29 | 7467 | 7467 | 7448 | 19 | 0.997455 | 0.997455 |
| P04637 | function | P53_HUMAN_Giacomelli_2018_WT_Nutlin | 5a91fd89e27be9b564168568b52f3daac06fabdbad9c8f86dc7a0d21c9c5ae67 | 7467 | 7467 | 7448 | 19 | 0.997455 | 0.997455 |
| P04637 | function | P53_HUMAN_Kotler_2018 | 0e6fd5232d1a6893fb310fea7d433b11dc6d1be708bc430b00075e27e9ecf886 | 1048 | 7467 | 1048 | 0 | 1.000000 | 0.140351 |
| P60484 | stability | PTEN_HUMAN_Matreyek_2021 | 1c52aba95950c6d3b1ac8320df4cb99a79ae97353bd43e24c87ef78dbb02e636 | 5083 | 7657 | 5083 | 0 | 1.000000 | 0.663837 |
| P60484 | function | PTEN_HUMAN_Mighell_2018 | d532bed24c80449936dd61cf303225d78e6e9963a58165c1c36dff92c89557e1 | 7260 | 7657 | 7260 | 0 | 1.000000 | 0.948152 |

All PTEN assay keys are represented in the P60484 scored pool. Three full Giacomelli TP53 assays have a same-position wild-type mismatch for the 19 R72 substitution keys; the Kotler TP53 assay keys match. These rows are not silently coerced. The archive CSV uses the verified mutant column mutant; the reference metadata field says Allele.

## Held-out labels and Tier-1 feature intersections

The feature rows and held-out label keys below are local real data. Predictions for each preregistered held-out protein were generated separately using the checked-in frozen model bundle; these candidate pools are listed in the JSON-rendered table below. No benchmark metrics are included in this inventory.

| Target | Protein ID | Label table | Label rows | Feature rows | Label keys in intersection | Label-key coverage | Cluster IDs |
|---|---|---|---:|---:|---:|---:|---|
| function | GLPA_HUMAN_Elazar_2016 | labels_function.parquet | 245 | 2850 | 245 | 1.000000 | GLPA_HUMAN_Elazar_2016 |
| function | IF1_ECOLI_Kelsic_2016 | labels_function.parquet | 1367 | 1368 | 1367 | 1.000000 | IF1_ECOLI_Kelsic_2016 |
| function | LYAM1_HUMAN_Elazar_2016 | labels_function.parquet | 359 | 7068 | 359 | 1.000000 | LYAM1_HUMAN_Elazar_2016 |
| function | NUD15_HUMAN_Suiter_2020 | labels_function.parquet | 2844 | 3116 | 2844 | 1.000000 | NUD15_HUMAN_Suiter_2020 |
| stability | 1H8K.pdb_R44S | labels_ddg.parquet | 1010 | 1064 | 1010 | 1.000000 | 1H8K.pdb_R44S |
| stability | 2KVV.pdb | labels_ddg.parquet | 1027 | 1159 | 1027 | 1.000000 | 2KVV.pdb |
| stability | 2MXD.pdb | labels_ddg.parquet | 989 | 1007 | 989 | 1.000000 | 2MXD.pdb |
| stability | EEHEE_rd2_0770.pdb | labels_ddg.parquet | 745 | 779 | 745 | 1.000000 | EEHEE_rd2_0770.pdb |
| stability | HHH_rd2_0090.pdb | labels_ddg.parquet | 772 | 817 | 772 | 1.000000 | HHH_rd2_0090.pdb |
| stability | XX|run7_0974_0003.pdb | labels_ddg.parquet | 842 | 893 | 842 | 1.000000 | XX|run7_0974_0003.pdb |
| stability | r11_80_TrROS_Hall.pdb | labels_ddg.parquet | 922 | 931 | 922 | 1.000000 | r11_80_TrROS_Hall.pdb |
| stability | v2_2KIS.pdb | labels_ddg.parquet | 1083 | 1083 | 1083 | 1.000000 | v2_2KIS.pdb |

<!-- LOOP:GENERATED-POOLS:BEGIN -->

## Frozen-model-generated held-out candidate pools

This table is rendered from `DATA_INVENTORY.json`. Each pool was generated from the checksum-verified Tier-1 feature table using the checked-in frozen model bundle; row and file hashes are verified by the pool loader.

| Protein ID | Target | Split | Prediction rows | Predictions SHA-256 | Features SHA-256 | Model-manifest SHA-256 | Provenance record | Source |
|---|---|---|---:|---|---|---|---|---|
| `GLPA_HUMAN_Elazar_2016` | `function` | `test` | `2850` | `50813d896df7c1a2ecaf390b08863a1eebb75b54dcdfec52e09684530f313823` | `5d822bbc957bf410bacec600a91b00ee2a6ed2ec77f7656a06f2796fb9340e20` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` | `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/lab_loop_pools/GLPA_HUMAN_Elazar_2016/pipeline_summary.json` | `pipeline-generated with frozen Tier-1 models from verified Tier-1 features` |
| `IF1_ECOLI_Kelsic_2016` | `function` | `test` | `1368` | `a19b345c682de2f39d90935e7ea66673e23cec8cfcc2f8ee58f449ccf2652a45` | `a0b91012afb77e5f34caff43ffe361f1e21f79ba4acd7c4b10a9f5034c95e7f7` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` | `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/lab_loop_pools/IF1_ECOLI_Kelsic_2016/pipeline_summary.json` | `pipeline-generated with frozen Tier-1 models from verified Tier-1 features` |
| `LYAM1_HUMAN_Elazar_2016` | `function` | `dev` | `7068` | `9438498c0eeeaadd20b340b7b80f6c88109e6b644c0fa3f033374761c5e05023` | `46c88870447efad306cbd47f64ae8edbe9d440a98cdcc3e73c0a32372b636f97` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` | `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/lab_loop_pools/LYAM1_HUMAN_Elazar_2016/pipeline_summary.json` | `pipeline-generated with frozen Tier-1 models from verified Tier-1 features` |
| `NUD15_HUMAN_Suiter_2020` | `function` | `dev` | `3116` | `73148038eb79f77f8f890d8357f499751b47526a4faf9657188312858d30c165` | `4567d89012769b43be54461f457402c406a9fc105adedc5c18015554e516019b` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` | `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/lab_loop_pools/NUD15_HUMAN_Suiter_2020/pipeline_summary.json` | `pipeline-generated with frozen Tier-1 models from verified Tier-1 features` |
| `1H8K.pdb_R44S` | `stability` | `dev` | `1064` | `cf0d7e686c69f3df5bbdfdf2fe41e6423d92d55f9a3720e8df4c0dfec5006507` | `37a7a550fe36075c6fdff4e60cbe1d9e7332544f270b1a1974abe0e62b198489` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` | `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/lab_loop_pools/1H8K.pdb_R44S/pipeline_summary.json` | `pipeline-generated with frozen Tier-1 models from verified Tier-1 features` |
| `2KVV.pdb` | `stability` | `dev` | `1159` | `ae1ccb6a5f8d6517efc47dfbb40e881237b142215e06652911475e5950e1fdc4` | `75c318a3dd2068e4b3420c4756e1b6d6b0fb18dd13230e764d388f3ced3db4b9` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` | `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/lab_loop_pools/2KVV.pdb/pipeline_summary.json` | `pipeline-generated with frozen Tier-1 models from verified Tier-1 features` |
| `2MXD.pdb` | `stability` | `test` | `1007` | `f0aacc52b772de253bf88e6dd4d1fe394856c65633d6a7bbacb3d4806783d18e` | `725b8e03c3b12baa71e9fb66935aead002d823a047c530cf2ebf1ce57e26d605` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` | `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/lab_loop_pools/2MXD.pdb/pipeline_summary.json` | `pipeline-generated with frozen Tier-1 models from verified Tier-1 features` |
| `EEHEE_rd2_0770.pdb` | `stability` | `dev` | `779` | `e94c7a60beeae7aa0922f61b69395b08f47513c8b8cb595fd1c94e5be6546f58` | `d4734f43d1d31b451c1d45756dafb014de88f7147bcffe75ac0cea86e90e5176` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` | `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/lab_loop_pools/EEHEE_rd2_0770.pdb/pipeline_summary.json` | `pipeline-generated with frozen Tier-1 models from verified Tier-1 features` |
| `HHH_rd2_0090.pdb` | `stability` | `test` | `817` | `130dfabe649a9a3f387afd497ef18c2dd9efec4d8240febdd4f8a2ddbac702f4` | `8a6714db5980779b0fa9ad594fa5fd57d26677879948ce6319c05bec933cab40` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` | `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/lab_loop_pools/HHH_rd2_0090.pdb/pipeline_summary.json` | `pipeline-generated with frozen Tier-1 models from verified Tier-1 features` |
| `XX\|run7_0974_0003.pdb` | `stability` | `test` | `893` | `1eb1bf053eff6f8293e336dd5137cb8c320a6d32b7753133f7a4f821c0e5786d` | `7818b8894f1c1a91bfc90953506c45ec5745266de32c27f5ca962656d7389bc8` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` | `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/lab_loop_pools/XX_run7_0974_0003.pdb/pipeline_summary.json` | `pipeline-generated with frozen Tier-1 models from verified Tier-1 features` |
| `r11_80_TrROS_Hall.pdb` | `stability` | `test` | `931` | `68af7866be5d34a70b24e7b1ccbe60e6016011116be8df0c7009a98ae0ee144f` | `dbfde4f2ea5855ff7e92548dffeea59877d467465e3c42cba55b318a48890acb` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` | `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/lab_loop_pools/r11_80_TrROS_Hall.pdb/pipeline_summary.json` | `pipeline-generated with frozen Tier-1 models from verified Tier-1 features` |
| `v2_2KIS.pdb` | `stability` | `dev` | `1083` | `94b47239006c002c113c48ffe739462cab80c2be6bee091eef5fe2c7874a6822` | `dfdd63cbb81f9a66ea7be3c430c9b796bb10caa30a9feda3541ebdc3f7684791` | `1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5` | `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/lab_loop_pools/v2_2KIS.pdb/pipeline_summary.json` | `pipeline-generated with frozen Tier-1 models from verified Tier-1 features` |

<!-- LOOP:GENERATED-POOLS:END -->

Exact held-out `assay_id`, label `source`, and train/test membership are recorded in `DATA_INVENTORY.json`. The frozen model JSONs contain training-cohort counts but not member IDs; the inventory derives member and cluster lists from the checksum-verified label tables' `split_id` field and checks the protein counts against the frozen metadata. The committed `configs/loop.yaml` records the separate deterministic dev/test split; `docs/loop/PREREG.md` freezes that assignment before any held-out evaluation.

## Source and frozen-model checksums

| Local source file | SHA-256 | Recorded source URL |
|---|---|---|
| /Users/parthsrivastava/Developer/xynapse-ai/data/raw/proteingym/DMS_ProteinGym_substitutions.zip | 3a83766254ac9ac9984ec25cb73c6e010ea4418f5e35f143933e6b6e6473b921 | https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip |
| /Users/parthsrivastava/Developer/xynapse-ai/data/raw/proteingym/DMS_substitutions.csv | a8f498011532a74aa9fe556a50555a75e928c5837d19c06a87592ae04049b308 | https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_substitutions.csv |
| /Users/parthsrivastava/Developer/xynapse-ai/data/raw/tsuboyama/Single_DMS_list.csv | 8254a5a3ffbacdaac47660ca7a7e24ce155f92b2274a616c00803dab8cb25079 | https://zenodo.org/api/records/7992926/files/Processed_K50_dG_datasets.zip/content |
| /Users/parthsrivastava/Developer/xynapse-ai/data/raw/tsuboyama/Tsuboyama2023_Dataset1_20230416.csv | 701647b9cc330c2cb5cbd5c1f003e39147cffdf2c330af7c278b1c97d73e0c8a | https://zenodo.org/api/records/7992926/files/Processed_K50_dG_datasets.zip/content |
| /Users/parthsrivastava/Developer/xynapse-ai/data/raw/tsuboyama/biorxiv_v1.full.html | 7f230b4f7feec3732a241663a6958820839ad443fa44b8b010be5e42c62b5813 | https://www.biorxiv.org/content/10.1101/2022.12.06.519132v1.full |

ProteinGym assay archive SHA-256: 3a83766254ac9ac9984ec25cb73c6e010ea4418f5e35f143933e6b6e6473b921
Model artifact manifest SHA-256: 1489563f242f965959f8bed908daae2bd59fb5a3f0bb4030f23685cdf04c96a5
Frozen model bundle archive SHA-256: 611ab92e2d4569155f4cf8625017674368b5d9f898a800ddaaa13835ae4239c0

No pipeline_summary.json accompanied the supplied processed tables. Provenance validation for the adapter must bind the verified pool file digest to the frozen model manifest and record an equivalent provenance artifact before product loading.

Predictions are computational hypotheses, not experimental findings.
