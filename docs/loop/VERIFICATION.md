# Saved-results verification — real-data Lab Loop

**Scope and integrity.** This is a read-only audit of the registered held-out evaluation. The held-out evaluator was not run; `reports/loop/aggregated.json`, `reports/loop/frozen_loop_params.json`, all held-out episode JSONs, and all held-out checkpoint wrappers were only read. The one additional calculation requested here is the label-shuffle negative control on preregistered **dev** assays only; it used the existing frozen dev parameters and did not write or alter any file under `reports/loop/`. The only repository changes for this audit are documentation-area files under `docs/loop/`.

Numbers displayed in the EF and diagnostic tables are rounded for legibility. The cited JSON/checkpoint paths and, for the dev-only control, its preserved script and command output are the sources of record. Dataset hashes below are SHA-256.

## 1. Test setup and data coverage

The registered held-out run declares `data_origin: REAL`, `split: test`, `mode: full`, `n_seeds: 30`, and the preregistered assay IDs in `reports/loop/aggregated.json`. The test assignments are also in `docs/loop/PREREG.md` and `configs/loop.yaml`. All six test `protein_id` values equal their `assay_id` values in this run.

`top_q = 0.10`; `rounds = 6`; `batch_size = 12`; therefore `B = 72` queries per episode. The full seed list is the `seed_values` array in `reports/loop/aggregated.json` (from `20261129` through `20261158`, inclusive). The top-q set is computed within each assay's scored/label intersection; `top_q_count` is stored in each episode under `pool`.

| Target | Protein ID | Assay ID | Scored pool rows | Assay-label rows | Scored ∩ labelled | Intersection / scored | Intersection / labels |
|---|---|---|---:|---:|---:|---:|---:|
| Function | `IF1_ECOLI_Kelsic_2016` | `IF1_ECOLI_Kelsic_2016` | 1,368 | 1,367 | 1,367 | 99.927% | 100% |
| Function | `GLPA_HUMAN_Elazar_2016` | `GLPA_HUMAN_Elazar_2016` | 2,850 | 245 | 245 | 8.596% | 100% |
| Stability | `HHH_rd2_0090.pdb` | `HHH_rd2_0090.pdb` | 817 | 772 | 772 | 94.492% | 100% |
| Stability | `2MXD.pdb` | `2MXD.pdb` | 1,007 | 989 | 989 | 98.213% | 100% |
| Stability | `XX|run7_0974_0003.pdb` | `XX|run7_0974_0003.pdb` | 893 | 842 | 842 | 94.289% | 100% |
| Stability | `r11_80_TrROS_Hall.pdb` | `r11_80_TrROS_Hall.pdb` | 931 | 922 | 922 | 99.033% | 100% |

**Sources:** `reports/loop/aggregated.json` → `assays`, `seed_values`, `n_seeds`, `split`, and `dataset_checksums`; `configs/loop.yaml` → `top_q`, `rounds`, and `batch_size`; exact assignments in `docs/loop/PREREG.md`. The complete per-assay feature, prediction, model-manifest, and label checksums are in `reports/loop/aggregated.json` → `dataset_checksums`; the processed-label table checksums are also in `docs/loop/DATA_INVENTORY.json`.

## 2. Held-out EF@B by assay, condition, and strategy

Each cell is the mean EF@B with its 95% percentile-bootstrap CI over the registered seeds. The primary metric implementation and the two-sided bootstrap aggregation are in `src/xynapse/loop/metrics.py`; the saved per-assay means and CI bounds are in `reports/loop/aggregated.json` → `aggregate_by_target.*.by_assay_condition_strategy`. A collapsed CI means all seed-level values for that strategy were identical at the stored precision.

### Function — `as_is`

| Assay | `random` | `zeroshot_naive_sign` | `zeroshot_oracle_sign` | `adaptive_greedy` | `max_variance` | `adaptive_ucb` | `adaptive_full` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GLPA_HUMAN_Elazar_2016` | 1.019 [0.926, 1.106] | 0.139 [0.139, 0.139] | 1.806 [1.806, 1.806] | 2.361 [2.361, 2.361] | 1.111 [1.111, 1.111] | 2.222 [2.222, 2.222] | 2.500 [2.500, 2.500] |
| `IF1_ECOLI_Kelsic_2016` | 1.019 [0.875, 1.162] | 0.000 [0.000, 0.000] | 3.333 [3.333, 3.333] | 2.500 [2.500, 2.500] | 1.250 [1.250, 1.250] | 1.944 [1.944, 1.944] | 1.806 [1.806, 1.806] |

### Function — `sign_flipped`

| Assay | `random` | `zeroshot_naive_sign` | `zeroshot_oracle_sign` | `adaptive_greedy` | `max_variance` | `adaptive_ucb` | `adaptive_full` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GLPA_HUMAN_Elazar_2016` | 1.019 [0.926, 1.106] | 1.806 [1.806, 1.806] | 1.806 [1.806, 1.806] | 2.361 [2.361, 2.361] | 1.111 [1.111, 1.111] | 2.222 [2.222, 2.222] | 2.500 [2.500, 2.500] |
| `IF1_ECOLI_Kelsic_2016` | 1.019 [0.875, 1.162] | 3.333 [3.333, 3.333] | 3.333 [3.333, 3.333] | 2.500 [2.500, 2.500] | 1.250 [1.250, 1.250] | 1.944 [1.944, 1.944] | 1.806 [1.806, 1.806] |

### Stability — `as_is`

| Assay | `random` | `zeroshot_naive_sign` | `zeroshot_oracle_sign` | `adaptive_greedy` | `max_variance` | `adaptive_ucb` | `adaptive_full` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `2MXD.pdb` | 0.949 [0.824, 1.097] | 6.944 [6.944, 6.944] | 6.944 [6.944, 6.944] | 5.417 [5.417, 5.417] | 2.778 [2.778, 2.778] | 5.694 [5.694, 5.694] | 5.972 [5.972, 5.972] |
| `HHH_rd2_0090.pdb` | 1.028 [0.917, 1.134] | 6.944 [6.944, 6.944] | 6.944 [6.944, 6.944] | 5.139 [5.139, 5.139] | 1.944 [1.944, 1.944] | 5.556 [5.556, 5.556] | 5.556 [5.556, 5.556] |
| `XX|run7_0974_0003.pdb` | 0.949 [0.847, 1.065] | 5.694 [5.694, 5.694] | 5.694 [5.694, 5.694] | 5.139 [5.139, 5.139] | 3.194 [3.194, 3.194] | 5.000 [5.000, 5.000] | 4.861 [4.861, 4.861] |
| `r11_80_TrROS_Hall.pdb` | 1.065 [0.949, 1.181] | 5.000 [5.000, 5.000] | 5.000 [5.000, 5.000] | 4.583 [4.583, 4.583] | 1.528 [1.528, 1.528] | 4.444 [4.444, 4.444] | 4.444 [4.444, 4.444] |

### Stability — `sign_flipped`

| Assay | `random` | `zeroshot_naive_sign` | `zeroshot_oracle_sign` | `adaptive_greedy` | `max_variance` | `adaptive_ucb` | `adaptive_full` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `2MXD.pdb` | 0.949 [0.824, 1.097] | 0.000 [0.000, 0.000] | 6.944 [6.944, 6.944] | 5.417 [5.417, 5.417] | 2.778 [2.778, 2.778] | 5.694 [5.694, 5.694] | 5.972 [5.972, 5.972] |
| `HHH_rd2_0090.pdb` | 1.028 [0.917, 1.134] | 0.000 [0.000, 0.000] | 6.944 [6.944, 6.944] | 5.139 [5.139, 5.139] | 1.944 [1.944, 1.944] | 5.556 [5.556, 5.556] | 5.556 [5.556, 5.556] |
| `XX|run7_0974_0003.pdb` | 0.949 [0.847, 1.065] | 0.000 [0.000, 0.000] | 5.694 [5.694, 5.694] | 5.139 [5.139, 5.139] | 3.194 [3.194, 3.194] | 5.000 [5.000, 5.000] | 4.861 [4.861, 4.861] |
| `r11_80_TrROS_Hall.pdb` | 1.065 [0.949, 1.181] | 0.000 [0.000, 0.000] | 5.000 [5.000, 5.000] | 4.583 [4.583, 4.583] | 1.528 [1.528, 1.528] | 4.444 [4.444, 4.444] | 4.444 [4.444, 4.444] |

## 3. Win / tie / loss definitions and counts

The unit counted is one assay, not one seed. For each target, condition, assay, and strategy, first take the saved mean EF@B across seeds; compare `adaptive_full`'s mean with the named baseline's mean. A **win** is strictly greater, a **loss** is strictly lower, and a **tie** is an absolute mean difference at or below `1e-12`, matching the comparison tolerance in `src/xynapse/loop/metrics.py`. The denominator is the number of test assays for that target: the function comparisons are out of two assays and stability comparisons are out of four.

| Target | Condition | vs `random` W/T/L | vs `zeroshot_naive_sign` W/T/L | vs `zeroshot_oracle_sign` W/T/L |
|---|---|---:|---:|---:|
| Function | `as_is` | 2/0/0 | 2/0/0 | 1/0/1 |
| Function | `sign_flipped` | 2/0/0 | 1/0/1 | 1/0/1 |
| Stability | `as_is` | 4/0/0 | 0/0/4 | 0/0/4 |
| Stability | `sign_flipped` | 4/0/0 | 4/0/0 | 0/0/4 |

The random and oracle-sign counts are also in `reports/loop/aggregated.json` → `aggregate_by_target.*.across_assay_comparisons`; naive-sign counts above are recomputed from the same saved per-assay means. The oracle-sign comparator is deliberately favorable: it knows the relation sign from the full oracle and is not deployable in a real assay.

## 4. Direction inference versus labels used (`sign_flipped`)

This table uses only `adaptive_full` episodes in the `sign_flipped` condition. Each cell is `correct / resolved (resolved / 30 seeds)`. “Resolved” means the saved round's direction CI excluded zero and `direction_correct` was non-null; the accuracy denominator is resolved episodes only. An em dash means no episodes resolved, not zero accuracy. Values are read from each saved episode's `rounds` (`cumulative_queries`, `direction_state`, `direction_correct`) and compared with its saved `true_direction_sign`.

| Assay | 12 labels | 24 labels | 36 labels | 48 labels | 60 labels | 72 labels |
|---|---:|---:|---:|---:|---:|---:|
| `2MXD.pdb` | 14/14 (14/30) | 30/30 (30/30) | 30/30 (30/30) | 30/30 (30/30) | 30/30 (30/30) | 30/30 (30/30) |
| `GLPA_HUMAN_Elazar_2016` | — (0/30) | — (0/30) | — (0/30) | — (0/30) | — (0/30) | — (0/30) |
| `HHH_rd2_0090.pdb` | 30/30 (30/30) | 30/30 (30/30) | 30/30 (30/30) | 30/30 (30/30) | 30/30 (30/30) | 30/30 (30/30) |
| `IF1_ECOLI_Kelsic_2016` | 29/29 (29/30) | — (0/30) | — (0/30) | — (0/30) | — (0/30) | — (0/30) |
| `XX|run7_0974_0003.pdb` | — (0/30) | 30/30 (30/30) | 30/30 (30/30) | 30/30 (30/30) | 30/30 (30/30) | 30/30 (30/30) |
| `r11_80_TrROS_Hall.pdb` | — (0/30) | — (0/30) | 30/30 (30/30) | 30/30 (30/30) | 30/30 (30/30) | 30/30 (30/30) |

The table is a descriptive per-round summary; resolution is not monotone in every assay. In particular, an earlier resolved state must not be presented as a guarantee that later rounds will remain resolved. **Source:** `reports/loop/episodes/*__test__sign_flipped__adaptive_full__seed-*.json`.

## 5. Adapter Spearman and interval coverage

Each cell below is `mean Spearman ρ / mean empirical coverage` over the registered seeds for `adaptive_full`. Spearman is adapter prediction versus oracle value on the then-unqueried pool; coverage is empirical coverage on that pool after the stated cumulative number of labels. The `as_is` and `sign_flipped` values are exactly equal for these two round fields in the saved adaptive-full episodes; the table therefore shows the shared value for both conditions. The paired episode fields were checked directly in `reports/loop/episodes/`.

| Assay | 12 labels | 24 labels | 36 labels | 48 labels | 60 labels | 72 labels |
|---|---:|---:|---:|---:|---:|---:|
| `2MXD.pdb` | 0.489 / 0.786 | 0.421 / 0.634 | 0.072 / 0.411 | 0.283 / 0.652 | 0.307 / 0.640 | 0.307 / 0.597 |
| `GLPA_HUMAN_Elazar_2016` | 0.430 / 0.807 | 0.489 / 0.760 | 0.503 / 0.885 | 0.414 / 0.863 | 0.409 / 0.843 | 0.292 / 0.815 |
| `HHH_rd2_0090.pdb` | 0.710 / 0.943 | 0.263 / 0.646 | 0.567 / 0.834 | 0.629 / 0.819 | 0.564 / 0.739 | 0.611 / 0.693 |
| `IF1_ECOLI_Kelsic_2016` | 0.462 / 0.587 | 0.425 / 0.780 | 0.496 / 0.831 | 0.491 / 0.810 | 0.452 / 0.712 | 0.453 / 0.733 |
| `XX|run7_0974_0003.pdb` | 0.432 / 0.933 | 0.330 / 0.960 | 0.343 / 0.947 | 0.307 / 0.951 | 0.294 / 0.962 | 0.326 / 0.960 |
| `r11_80_TrROS_Hall.pdb` | 0.386 / 0.786 | 0.419 / 0.807 | 0.234 / 0.852 | 0.255 / 0.840 | 0.222 / 0.856 | 0.279 / 0.864 |

The nominal interval coverage is `0.80` in `configs/loop.yaml`. The variance-inflation scalar was fit on dev episodes and then held fixed for test: function `1.2607816494733861`; stability `1.4988700259483547` (`reports/loop/frozen_loop_params.json` → `selection.*.variance_inflation`). Coverage is empirical, not a guarantee; test coverage varies materially by assay and label count. **Source for the trajectory values:** `reports/loop/episodes/` → each adaptive-full test episode's `rounds.adapter_oracle_spearman_unqueried` and `rounds.interval_coverage_unqueried`.

## 6. Real-label negative control on dev assays only

No saved label-shuffle negative-control result was found in the pre-existing loop reports/checkpoints or Phase 7 logs. Before running this control, `grep -RniE 'negative.control|label.shuffle|shuffle.*label|shuffle_labels|shuffled labels' reports/loop logs/loop_phase7* docs/loop` returned no matching lines (exit status `1`). To answer this requested check without touching held-out results, I ran `docs/loop/run_dev_shuffle_control.py` only on the six preregistered dev assays. It permutes each assay's complete measured-label vector across that assay's mutation keys separately for each registered seed, then runs `adaptive_full` using the already frozen dev parameters. It does not call `scripts/loop_evaluate_test.py`, does not read test episode values, and does not write any report JSON. Its only read of the test aggregate is to confirm the frozen-parameter checksum.

Each per-assay CI is a percentile bootstrap over that assay's registered seed/permutation runs. The macro result is an unweighted mean of per-assay means; its interval resamples the seed runs within each of the fixed dev assays, then averages across assays. Bootstrap replicate count and seed are from `configs/loop.yaml`. The preserved command output is `logs/loop_verification_dev_negative_control.log`; the command was:

```bash
timeout 1800 .venv/bin/python docs/loop/run_dev_shuffle_control.py \\
  --data-root /Users/parthsrivastava/Developer/xynapse-ai/data --workers 8 \\
  2>&1 | tee logs/loop_verification_dev_negative_control.log
```

| Dev assay | Adaptive-full EF@B mean | 95% CI | Null |
|---|---:|---:|---:|
| `1H8K.pdb_R44S` | 0.986 | [0.861, 1.120] | 1.0 |
| `2KVV.pdb` | 0.977 | [0.856, 1.093] | 1.0 |
| `EEHEE_rd2_0770.pdb` | 1.000 | [0.875, 1.125] | 1.0 |
| `LYAM1_HUMAN_Elazar_2016` | 1.097 | [0.991, 1.208] | 1.0 |
| `NUD15_HUMAN_Suiter_2020` | 0.977 | [0.907, 1.051] | 1.0 |
| `v2_2KIS.pdb` | 0.944 | [0.856, 1.033] | 1.0 |
| **Unweighted macro mean across these fixed dev assays** | **0.997** | **[0.954, 1.043]** | **1.0** |

The macro interval contains the null; this dev-only negative control does not show adaptive-full enrichment above random under the label-to-variant signal destruction. It is not a held-out performance result or a headline claim. Inputs are the checksum-verified dev labels and provenance-verified real pools recorded in `docs/loop/DATA_INVENTORY.json`; frozen parameters are `reports/loop/frozen_loop_params.json`. The exact label-table hashes are listed in section 7.

## 7. Independent EF recomputation from labels and saved query keys

The separate read-only checker is `docs/loop/recompute_saved_ef.py`. It reads the checksum-verified processed assay-label Parquet files and the nested episode payloads in `reports/loop/checkpoints/test-episodes/`. It reconstructs the top-q keys from the assay values, objective, condition, and stable mutation-key ordering; then recomputes EF from the flattened saved `rounds[].batch_keys`. Saved EF is used only for the final comparison. The checker does not read candidate features/predictions and does not invoke acquisition or the evaluator.

Command:

```bash
.venv/bin/python docs/loop/recompute_saved_ef.py \
  --data-root /Users/parthsrivastava/Developer/xynapse-ai/data
```

Verified input label hashes:

- `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/labels_ddg.parquet` — `19c7dfe3c2ac0d608209e4ca5e9c70936dc448cd3cf724288f0d0748d84af65f`.
- `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/labels_function.parquet` — `c09f6d98281b4ce585a9673e4f3884bcf8eb4dbeb7968518ff135a94dd84392b`.

Checker output: `episodes_checked=2520`; `differences_over_1e-12=0`; `max_abs_difference=0`. The reported worst-case example is `function__GLPA_HUMAN_Elazar_2016-f53254a01654__as_is__adaptive_full__seed-20261129.json`: recomputed EF@B `2.5`, saved EF@B `2.5`. All query keys were found in the verified label tables, and each reconstructed pool size and top-q count matched the checkpoint metadata. The same checksums appear in `docs/loop/DATA_INVENTORY.json` and the test aggregate's per-assay `dataset_checksums`.

## 8. Git chronology and frozen-parameter identity

The requested Git evidence (`git log --format='%h %ad %s' --date=iso`) is:

```text
8f166fd 2026-11-29 11:20:12 +0530 loop(phase-7): preregister split
06d1f17 2026-11-29 15:06:23 +0530 loop(phase-7): freeze dev-selected parameters
ca282b9 2026-11-29 15:12:42 +0530 loop(phase-7): checkpoint parallel test episodes
3312aea 2026-11-29 15:35:02 +0530 loop(phase-7): finalize real-data evaluation
```

The full pre-registration SHA recorded in `docs/loop/PREREG.md` is `8f166fd61ba7ac5a3ae624f1c39692975c76221f`. The first commit that adds any path under `reports/loop/checkpoints/test-episodes/` is `3312aea`, at `2026-11-29 15:35:02 +0530`; this Git-recorded checkpoint time is `28 minutes 39 seconds` after the dev-freeze commit at `15:06:23 +0530`. The evaluator/checkpoint-writer commit is `ca282b9`, after the freeze and before the held-out result commit. The run log records checkpoint save order but has no wall-clock timestamp per checkpoint, so the exact original filesystem creation time is not recoverable; the timestamp above is the earliest verifiable Git addition time, not a claim about the first write's wall clock.

Frozen-parameter SHA-256 at the freeze commit (`git show 06d1f17:reports/loop/frozen_loop_params.json`) and at the audited HEAD file are identical:

```text
freeze_commit_sha256 4c7ade110e184db31b40e9936616e86982d51e10b006f96bef41ad1d2a15991e
head_sha256          4c7ade110e184db31b40e9936616e86982d51e10b006f96bef41ad1d2a15991e
byte_identical       True
```

The same frozen-parameter hash is recorded in `reports/loop/aggregated.json` and the held-out episode/checkpoint metadata.

## 9. Checkpoint-wrapper migration integrity

The saved migration log output is:

```text
PROVENANCE_WRAPPER_MIGRATION_PASS 2520 episode payload digests unchanged
```

Source: `logs/loop_phase7_checkpoint_provenance_migration.log`; the migration is also described in `docs/loop/BLOCKERS.md` under “Phase 7 checkpoint provenance wrapper.” The recorded migration copied wrapper provenance fields from existing checkpoint metadata and compared each embedded episode's canonical digest; it did not rerun an episode or metric.

As a separate current-state cross-check, canonical SHA-256 digests of the payloads in `reports/loop/episodes/` were compared with the nested `episode` objects in `reports/loop/checkpoints/test-episodes/`: `2520` episode mirrors, `2520` wrappers, `2520` equal canonical payloads, and `0` mismatches. This comparison validates the current duplicate representations. The historical migration log preserves the aggregate before/after pass line above, but not a per-episode before/after digest listing; no individual historical digest pair is claimed here.

## 10. Training-cohort and cluster leakage check

Training membership was reconstructed from the checksum-verified processed label tables' `split_id == train` rows and their `cluster_id` values, then cross-checked against `n_proteins` in the frozen model metadata JSON. This is the documented membership method in `docs/loop/DECISIONS.md`; the checked-in member lists are also recorded in `docs/loop/DATA_INVENTORY.json`. The test memberships come from the preregistered `split == test` assignments in `configs/loop.yaml` / `docs/loop/PREREG.md`.

Read-only assertion output:

```text
function: labels_function.parquet sha256=c09f6d98281b4ce585a9673e4f3884bcf8eb4dbeb7968518ff135a94dd84392b
  model metadata=models/esm2_t12_35M/function_tier1.json; n_proteins=26; train proteins=26; train clusters=25
  test proteins=[GLPA_HUMAN_Elazar_2016, IF1_ECOLI_Kelsic_2016]
  protein overlap=[]; cluster overlap=[]
  ASSERTION PASS: no train/test protein or cluster overlap
stability: labels_ddg.parquet sha256=19c7dfe3c2ac0d608209e4ca5e9c70936dc448cd3cf724288f0d0748d84af65f
  model metadata=models/esm2_t12_35M/stability_tier1.json; n_proteins=52; train proteins=52; train clusters=40
  test proteins=[2MXD.pdb, HHH_rd2_0090.pdb, XX|run7_0974_0003.pdb, r11_80_TrROS_Hall.pdb]
  protein overlap=[]; cluster overlap=[]
  ASSERTION PASS: no train/test protein or cluster overlap
```

The frozen JSONs supply the expected training-protein counts, not a complete ID list; actual IDs and cluster IDs above come from the verified `train` rows in the label tables and were checked against those counts. The test proteins and assay IDs are the six entries in the real test aggregate.

## 11. What these results do and do not support

**Can be said:** this is a real-label retrospective DMS-oracle evaluation on the six registered test assays, with the query budgets, seeds, pools, and per-assay outcomes shown above. Descriptively, `adaptive_full` exceeds `random` on every test assay in both conditions. It does **not** beat every non-random baseline: it loses to the deliberately favorable oracle-sign baseline on all four stability test assays and is mixed against that baseline on function. The sign-flipped runs show why fixed project-sign assumptions can fail; the adapter's direction state is not always resolved, as the per-assay table makes explicit. The dev-only shuffled-label control is centered at EF@B `1.0` and its macro interval includes `1.0`, consistent with removal of variant-specific signal.

**Cannot be said:** the results do not establish prospective wet-lab benefit, clinical validity, or universal superiority of `adaptive_full`. DMS labels used as a sealed oracle are not wet-lab experiments. The zero-shot oracle-sign baseline is not available at proposal time. The function test cohort has two assays and stability has four; although the data inventory meets its availability gate for stability, the saved aggregate marks cross-assay inference **descriptive only** for both targets under the preregistered rule requiring at least six assays for Wilcoxon inference. No significance claim is made. Intervals are empirical after a single variance-inflation scalar fitted on dev data; acquisition-biased labels make split-conformal coverage invalid. The repository's ESM-2 pre-training exposure caveat and all existing limitations remain in force. Predictions are computational hypotheses, not experimental findings.

**Authoritative results:** `reports/loop/aggregated.json` and its per-seed files under `reports/loop/episodes/` / `reports/loop/checkpoints/test-episodes/`. No held-out result was regenerated for this verification.
