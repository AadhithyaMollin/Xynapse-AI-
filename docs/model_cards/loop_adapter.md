# Xynapse Lab Loop adapter model card

## Intended use

The adapter ranks scored single-amino-acid substitutions for follow-up in a user-defined assay. It uses frozen Tier-1 candidate features and outputs plus the user's measured assay values. It is intended for research prioritization and hypothesis generation, not clinical decisions or as a substitute for experimental measurement.

## Model and inputs

A grouped Bayesian linear adapter gives frozen-model anchor features weaker shrinkage than residual Tier-1 features, fits uncertainty from the assay observations, and infers anchor-to-assay direction from observed labels. The acquisition policy balances predicted objective value, epistemic uncertainty, and position-level diversity. Frozen base models are not refit or recalibrated by this feature.

Evaluation data origin: `REAL`. The registered held-out evaluation uses `2MXD.pdb`, `GLPA_HUMAN_Elazar_2016`, `HHH_rd2_0090.pdb`, `IF1_ECOLI_Kelsic_2016`, `XX|run7_0974_0003.pdb`, `r11_80_TrROS_Hall.pdb`. Dev-tuning inputs are separately recorded in `reports/loop/frozen_loop_params.json`.

## Evaluation summary

The primary metric is EF@B. Per-assay results, bootstrap intervals, target-level win/tie/loss counts, sign-flip checks, and empirical interval coverage are generated from `reports/loop/aggregated.json` and the per-seed episode JSON. Cross-assay results are descriptive only at the available assay counts. The adaptive policy's advantage over random does not imply an advantage over the deliberately favorable oracle-sign baseline.

The frozen parameter selection and variance-inflation calibration use dev data; the held-out split is evaluated once. Dataset IDs, checksums, split, and preregistration metadata are recorded in the aggregate JSON and `docs/loop/DATA_INVENTORY.md`.

## Limitations and ethical considerations

- Measured DMS labels used by the simulator represent a database-label oracle, not a wet-lab result.
- Acquisition-biased observations invalidate split-conformal coverage guarantees. Reported held-out coverage is empirical only.
- The frozen zero-shot signal is modest; adaptation can overfit small or unrepresentative assays.
- The frozen ESM-2 model inherits the repository's pre-training exposure caveat.
- Dataset coverage is limited to the recorded assays and scored/labeled intersections. Do not generalize beyond them without independent evaluation.
- Predictions are computational hypotheses, not experimental findings or clinical diagnoses.

## Reproducibility

Frozen parameter SHA-256: `4c7ade110e184db31b40e9936616e86982d51e10b006f96bef41ad1d2a15991e`. The selected parameters are recorded in `reports/loop/frozen_loop_params.json`; full provenance is in `reports/loop/aggregated.json`.

Predictions are computational hypotheses, not experimental findings.
