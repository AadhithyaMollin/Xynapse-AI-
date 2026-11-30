# Lab Loop v2 specification

Status: frozen for implementation by the V1 data-inventory gate. Real column and anchor decisions below are generated from `DATA_INVENTORY_V2.json`.

## Verified data contract

- Stability oracle value: `ddg` from `processed/labels_ddg.parquet`.
- Function oracle value: `score_norm` from `processed/labels_function.parquet`, matching the v1 real-assay loader in `scripts/run_loop_benchmark.py`.
- Mutation key: `protein_id`, `position`, `wt`, `mut`; positions are one-based. The Tier-1 pool is the checked-in `features_tier1.parquet`, joined by the full mutation key.
- Track L uses `esm_llr` as its only anchor because no row-level cluster-grouped OOF prediction table passed the verification requirements. The remaining verified Tier-1 feature columns are label-free residuals: `esm_wt_logp`, `esm_mut_logp`, `blosum62`, `d_hydropathy`, `d_volume`, `d_charge`, `esm_pos_mean_llr`, `esm_pos_min_llr`, `rel_position`, `wt`, `mut`.
- `ddg_pred`, `p_impact`, and their transforms are excluded from training-cohort feature matrices under R14. The saved inventory records the source table hashes, exact label/pool intersections, per-assay WT checks, and OOF search evidence.

## Feature groups and assay model

For each assay, candidate-pool-only statistics standardize features without using labels. Let `A` be the Track L anchor group and `R` the label-free residual group; `M = A ∪ R`. Position effects are assay-specific with `u ~ N(0, τ_P⁻¹ K)`, `K_ij = exp(-|i-j|/ell)`, and are represented as `u = C z`, `C Cᵀ = K + 1e-8 I`. The intercept has diffuse precision `1e-6`.

For assay `a`, the standardized response is

`y_a = b_a·1 + X_a (s_a θ + δ_a) + Z_a z_a + ε_a`, with `ε_a ~ N(0, σ² I)`.

`s_a ∈ {+1, -1}` is latent, with `P(s_a=+1)=π`; `+1` means the assay value increases with canonical `esm_llr`. `θ` is shared across permitted meta-training assays. `δ_a` has group-specific Gaussian precision for A and R; position effects use shared precision `τ_P`. Stability's project `ddg` sign convention and function's assay score are translated only at the UI layer; the orientation convention above is never changed.

## Meta-training and deployment

Fit separate stability and function priors. Assay responses are z-scored using the full assay during meta-training. `fit_meta` must reject any included assay whose protein or cluster is in the evaluation exclusion sets. Training-cohort frozen predictions are in-sample and are never anchors; Track L uses `esm_llr` unless a separately verified OOF anchor is added in a later committed decision.

At deployment, use labelled-response robust standardization only after the configured minimum label count; below it, preserve prior weights and use scale-free selection. The strict v2 YAML loader rejects unknown keys and supplies the registered posterior-update, orientation, EM, LOO, interval, and strategy defaults.

## Posterior, selection, and calibration

For each orientation, compute conjugate Gaussian posteriors and log evidence with Cholesky solves and logged jitter escalation. EM updates the shared mean, group precisions, noise variance, and orientation probability; likelihood monotonicity and the canonical-anchor sign convention are asserted.

Parallel Thompson sampling uses independent hash-derived RNG streams per batch slot. Each slot draws an orientation/component and posterior parameters, then selects its best unselected candidate. No separate explore fraction or UCB term is used by `v2_full`. Optional position caps and the registered UCB, no-position, no-meta, and no-mixture ablations share the same pool/label interface.

Direction is reported as posterior `P(s=+1 | data)` with the configured resolved/ambiguous/insufficient states. LOO residual inflation affects interval variance only, not acquisition. Mixture intervals are obtained by numerical inversion of the mixture CDF. Coverage and orientation reliability are empirical reports, not promises.

## Scope and evidence

The verified training-cohort inventory contains 52 stability assays and 26 function assays; per-assay pool sizes and coverage live in `DATA_INVENTORY_V2.json`. Held-out v1 assays and PTEN/TP53 case studies are exploratory only. No synthetic data, network inference, model retraining, or clinical claims are part of this specification.

Predictions are computational hypotheses, not experimental findings.
