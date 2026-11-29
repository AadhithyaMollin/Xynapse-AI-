# Lab Loop specification

Status: frozen for implementation and amended for the real-data-only resume. The candidate and observation field names below use the checked-in project mutation key (`protein_id`, `position`, `wt`, `mut`), Tier-1 feature names from `models/esm2_t12_35M/{stability_tier1,function_tier1}.json`, and frozen prediction names `ddg_pred` / `p_impact`. The supplied real inventory is recorded in `DATA_INVENTORY.json`; model and table provenance must be verified before product loading.

## Objects and sign semantics

A candidate pool belongs to one protein and one target (`stability` or `function`). It is formed by joining pipeline predictions and `features_tier1.parquet` on the unique mutation key. Positions are one-based; candidates are single substitutions. The full canonical Tier-1 feature inventory is `esm_llr`, `esm_wt_logp`, `esm_mut_logp`, `blosum62`, `d_hydropathy`, `d_volume`, `d_charge`, `esm_pos_mean_llr`, `esm_pos_min_llr`, `rel_position`, `wt`, and `mut`.

Observations contain `protein_id`, `position`, `wt`, `mut`, measured `value`, and optional `assay_id`. The objective direction (`maximize` or `minimize`) expresses the user's goal for the assay value and is always known. The relation sign between the frozen anchor score and assay value is a different quantity and is inferred from labels; it must never be conflated with objective direction. Stability `ddg_pred` uses the repo convention positive = destabilizing. `p_impact` is a probability for the repo's provisional pooled DMS-derived class; the assay adapter does not assume that its orientation is correct for a new assay.

## Bayesian adapter

`GroupedBayesianLinear` is NumPy-based. Candidate-pool feature statistics (never labels) standardize features. The anchor group contains up to the available columns among `ddg_pred`, clipped-logit `p_impact`, and `esm_llr`; the residual group contains the other numeric/categorical Tier-1 features after deterministic encoding. Candidate NaNs use per-column pool-median imputation; the imputed columns and counts are reported. Non-finite labels or non-imputable candidate columns fail with typed, actionable errors.

The model is `y = b + w_A·A + w_R·R + ε`, with Gaussian noise, group-specific isotropic Gaussian weight priors, and an unpenalized intercept. Center labels; do not divide by their standard deviation when the labeled count is below the evidence-fit threshold. Estimate group precisions and noise variance by bounded log-space marginal likelihood optimization with deterministic fixed restarts. Below the configured evidence-fit count, use configured priors; anchor shrinkage is weaker than residual shrinkage. Posterior prediction returns mean, epistemic variance, and total variance. Use Cholesky solves with bounded jitter escalation and surface any used jitter. The rank-one covariance update after a hypothetical observation is `Σ' = Σ − (ΣφφᵀΣ)/(σ² + φᵀΣφ)`; it is label-independent and supports greedy batch selection.

The adapter must support an empty training set, one label, constant labels, collinear features, and one feature without raw linear-algebra errors. Reject NaN/inf labels and non-imputable infinities. Pool median imputation must be fitted once on the complete candidate pool without labels.

## Direction inference

For the target's primary anchor orientation (`ddg_pred` for stability; clipped-logit `p_impact` for function), estimate Spearman correlation between labeled assay values and anchor scores. Bootstrap the correlation interval with the configured deterministic seed and bootstrap count. Return correlation, interval, and one of `resolved_positive`, `resolved_negative`, `ambiguous`, or `insufficient_data`. Below the minimum label count the result is insufficient; otherwise resolution requires the interval to exclude zero. The UI displays the state verbatim.

## Acquisition and baselines

`propose_batch(pool, labeled_keys, model_or_none, objective, k, config, seed)` returns key, predicted mean, epistemic standard deviation, acquisition score, reason (`cold_start`, `exploit`, or `explore`), and rank. It excludes labeled and duplicate keys and returns all remaining candidates if fewer than requested. Ties use the stable mutation key.

Cold start is direction agnostic: deterministic farthest-point selection in standardized residual-feature space, starting from the pool medoid, with stable key ties, coverage across positions, and the configured per-position cap. With labels, allocate the configured exploration fraction using ceiling; exploitation maximizes signed posterior mean plus the configured epistemic-UCB bonus; exploration maximizes epistemic standard deviation. Greedy covariance updates are shared after each pick. Enforce the per-position cap throughout.

Baseline strategies share the same interface: `random`, `zeroshot_oracle_sign`, `zeroshot_naive_sign`, `adaptive_greedy`, `max_variance`, `adaptive_ucb`, and `adaptive_full`. `zeroshot_oracle_sign` uses the full oracle correlation sign and is deliberately favorable to that baseline; this is disclosed in reports.

## Sealed oracle and real-data simulation

`SealedOracle` stores labels privately and exposes only `pool_keys` and `query(keys)`. Strategies receive the candidate features and only the queried history. Real simulation pools are the intersection of scored variants and oracle-labeled variants; top-q is calculated within that intersection. Each episode records cumulative queries, top-q hits, best-found pool percentile, adapter/oracle Spearman on unqueried candidates, empirical central-interval coverage, direction state, and direction correctness against the full-assay relation sign. The latter is evaluator-only and is never exposed to strategies except the deliberately favorable oracle-sign baseline.

Run `as_is` and `sign_flipped` conditions; in the latter negate assay values and reverse the objective accordingly. Product runs accept only verified real candidate pools and real assay labels. Every report artifact carries `data_origin: "REAL"`, dataset identifiers, and verified checksums. Planted synthetic fixtures are confined to `tests/loop/` for unit tests; there is no synthetic product mode, user-facing synthetic banner, benchmark artifact, or headline claim.

## Registered metrics

Primary metric: enrichment factor at final budget, `EF@B = (hits_in_top_q / n_queried) / q`, with `q` supplied by config. Implement vectorized and naive versions and assert equality. Compare the proposed strategy with random and the deliberately favorable oracle-sign zero-shot baseline.

Secondary/exploratory metrics are discovery-curve AUC, best-found percentile, Spearman versus labels acquired, direction correctness versus labels acquired, and interval coverage. Unit of analysis is assay/protein, not seed. Report per-assay seed means and bootstrap intervals, then across-assay wins/ties/losses. Wilcoxon p-values are permitted only when the assay count reaches the preregistered minimum; otherwise state “descriptive only.” Only the primary metric may support a headline claim.

## Calibration, data, and interpretation caveats

Use intervals `mean ± z·sqrt(total_var)·variance_inflation`. Fit one variance-inflation scalar on dev episodes only and report coverage on test; acquisition-biased labels make split-conformal coverage invalid. No OOF-based interval is required or assumed.

The repo's 35M zero-shot signal is modest; any gain must be attributed honestly to the adapter and demonstrated against baselines. DMS-as-oracle simulation is not a wet-lab result. ESM-2 pre-training exposure caveats and all existing repo limitations remain in force. Predictions are computational hypotheses, not experimental findings. Do not claim clinical validity. There are no LLM calls, inference-time network calls, or free-text biology generation; `evidence_text` remains template-based.

## Determinism and resource contract

All randomness uses explicit seeds from `configs/loop.yaml`. For equal inputs and seed, outputs must be bitwise identical; order-sensitive ties resolve by mutation key. Support quick and full benchmark modes; do not load more data than required. A per-protein candidate table is bounded by the canonical substitution count times sequence length.
