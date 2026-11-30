# O2 real-pool recovery record

Date: 2026-11-29 UTC. Source inventory: `docs/loop/DATA_INVENTORY.json`. The recorded whole-table hashes for `processed/predictions.parquet` (`2968d132a23633d7f90c6a8c075d820893e6aa864782129e77c98a93136b6598`, 15,124 rows) and `processed/features_tier1.parquet` (`35304ff669593fde16983dcc62cec11e86bfaa844346f1f366184c945f7b3fb2`, 216,258 rows) match the supplied data root. Filtering those verified tables yields provenance-validated case-study pools: PTEN/P60484, 7,657 rows; TP53/P04637, 7,467 rows.

The 12 missing dev/test prediction pools were regenerated with `scripts/loop_materialize_predictions.py` from the checksum-verified Tier-1 features and frozen model bundle. The input inventory was a temporary copy with only its `pipeline_generated_pools` output list cleared because the materializer refuses to overwrite already-registered entries; the committed inventory was not edited. The temporary inventory was not used as the verification oracle. Each copied pool passed `load_candidates` using its generated `pipeline_summary.json`, and both prediction and feature SHA-256 plus row counts match the original inventory exactly.

| Assay/protein ID | Target | Split | Rows | `predictions.parquet` SHA-256 | `features_tier1.parquet` SHA-256 |
|---|---|---:|---:|---|---|
| `GLPA_HUMAN_Elazar_2016` | function | test | 2850 | `50813d896df7c1a2ecaf390b08863a1eebb75b54dcdfec52e09684530f313823` | `5d822bbc957bf410bacec600a91b00ee2a6ed2ec77f7656a06f2796fb9340e20` |
| `IF1_ECOLI_Kelsic_2016` | function | test | 1368 | `a19b345c682de2f39d90935e7ea66673e23cec8cfcc2f8ee58f449ccf2652a45` | `a0b91012afb77e5f34caff43ffe361f1e21f79ba4acd7c4b10a9f5034c95e7f7` |
| `LYAM1_HUMAN_Elazar_2016` | function | dev | 7068 | `9438498c0eeeaadd20b340b7b80f6c88109e6b644c0fa3f033374761c5e05023` | `46c88870447efad306cbd47f64ae8edbe9d440a98cdcc3e73c0a32372b636f97` |
| `NUD15_HUMAN_Suiter_2020` | function | dev | 3116 | `73148038eb79f77f8f890d8357f499751b47526a4faf9657188312858d30c165` | `4567d89012769b43be54461f457402c406a9fc105adedc5c18015554e516019b` |
| `1H8K.pdb_R44S` | stability | dev | 1064 | `cf0d7e686c69f3df5bbdfdf2fe41e6423d92d55f9a3720e8df4c0dfec5006507` | `37a7a550fe36075c6fdff4e60cbe1d9e7332544f270b1a1974abe0e62b198489` |
| `2KVV.pdb` | stability | dev | 1159 | `ae1ccb6a5f8d6517efc47dfbb40e881237b142215e06652911475e5950e1fdc4` | `75c318a3dd2068e4b3420c4756e1b6d6b0fb18dd13230e764d388f3ced3db4b9` |
| `2MXD.pdb` | stability | test | 1007 | `f0aacc52b772de253bf88e6dd4d1fe394856c65633d6a7bbacb3d4806783d18e` | `725b8e03c3b12baa71e9fb66935aead002d823a047c530cf2ebf1ce57e26d605` |
| `EEHEE_rd2_0770.pdb` | stability | dev | 779 | `e94c7a60beeae7aa0922f61b69395b08f47513c8b8cb595fd1c94e5be6546f58` | `d4734f43d1d31b451c1d45756dafb014de88f7147bcffe75ac0cea86e90e5176` |
| `HHH_rd2_0090.pdb` | stability | test | 817 | `130dfabe649a9a3f387afd497ef18c2dd9efec4d8240febdd4f8a2ddbac702f4` | `8a6714db5980779b0fa9ad594fa5fd57d26677879948ce6319c05bec933cab40` |
| `XX|run7_0974_0003.pdb` | stability | test | 893 | `1eb1bf053eff6f8293e336dd5137cb8c320a6d32b7753133f7a4f821c0e5786d` | `7818b8894f1c1a91bfc90953506c45ec5745266de32c27f5ca962656d7389bc8` |
| `r11_80_TrROS_Hall.pdb` | stability | test | 931 | `68af7866be5d34a70b24e7b1ccbe60e6016011116be8df0c7009a98ae0ee144f` | `dbfde4f2ea5855ff7e92548dffeea59877d467465e3c42cba55b318a48890acb` |
| `v2_2KIS.pdb` | stability | dev | 1083 | `94b47239006c002c113c48ffe739462cab80c2be6bee091eef5fe2c7874a6822` | `dfdd63cbb81f9a66ea7be3c430c9b796bb10caa30a9feda3541ebdc3f7684791` |

The pool directories are in ignored `processed/lab_loop_pools/`; pool data and downloaded assay archives are not staged for commit. The materializer emitted a scikit-learn pickle-version warning, but its outputs passed the independent full SHA/row oracle above. No pool was accepted on row count alone.