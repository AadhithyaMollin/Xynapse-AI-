# Repository map (Phase 0)

This map records paths and schemas inspected in this checkout at base commit `ca87044eca110d922054cbbced7fce68090f2a7a`. It is not a claim that absent research data were inspected.

## Project layout and responsibilities

- `src/xynapse/` is the existing Python package. `schema.py` defines `AA`, `MUT_KEYS`, `POS_KEYS`, the Tier-1 feature inventory, and required schemas; `mutations.py` generates 1-based single substitutions; `features.py` validates/assembles Tier-1 features and writes ESM model IDs to Parquet metadata; `esm_scoring.py` scores substitutions; `pipeline.py` is the inference entry point. Other modules present include label construction, table validation, splits, frozen prediction, ranking, mechanisms, and metrics. Existing package files are protected by the Lab Loop scope rule.
- `app/app.py` is the single Streamlit app. Its main workspace has the existing `Overview`, `Mutation explorer`, `BIO-2 · PTEN`, `BIO-1 · Evidence`, and `Reports & methods` tabs. It resolves user pipeline output, processed data, or a visibly labelled demo fallback. `features_tier1.parquet` is joined only when it is adjacent to predictions.
- `tests/` has flat `test_*.py` modules for package behavior, data/model workflows, docs/audits, pipeline, and dashboard. New Lab Loop tests belong in `tests/loop/`.
- `scripts/` contains data inspection/build, model training/freeze, reports, audits, validation, packaging, and gate scripts. New Lab Loop scripts are restricted to the allowlisted loop filenames.
- `configs/config.yaml` is the existing model/pipeline config and is protected. It declares seed, paths, ESM settings, sign/numbering conventions, split settings, thresholds, and ranking/mechanism/reliability/sampling/function parameters.
- `requirements.txt` declares the project dependencies; `requirements.lock` pins the observed environment package versions. `pytest.ini` sets `pythonpath = src` and `testpaths = tests`.
- Data provenance, label conventions, split rules, model cards, deployment, limitations, and artifact-sharing guidance are in `docs/data_cards/`, `docs/model_cards/`, `docs/label_definitions.md`, `docs/limitations.md`, `docs/DEPLOY.md`, and `docs/SHARING_ARTIFACTS.md`.

## Verified model and feature contract

The frozen Tier-1 metadata files `models/esm2_t12_35M/stability_tier1.json`, `function_tier1.json`, and `FROZEN.json` list the same Tier-1 inventory: `esm_llr`, `esm_wt_logp`, `esm_mut_logp`, `blosum62`, `d_hydropathy`, `d_volume`, `d_charge`, `esm_pos_mean_llr`, `esm_pos_min_llr`, `rel_position`, `wt`, `mut`. Categorical fields are `wt` and `mut`. The model metadata records the ESM model as `facebook/esm2_t12_35M_UR50D` / `esm2_t12_35M`.

`src/xynapse/schema.py` declares a complete `features_tier1` table as mutation keys plus those feature columns. The actual `data/processed/features_tier1.parquet` is absent; therefore its physical Arrow dtypes were not observed. The on-disk writer in `src/xynapse/features.py` produces a table from the resulting pandas frame and records `esm_model` and `esm_model_short` schema metadata.

## Available parquet inventory and observed schemas

No `data/processed/` directory or local training/assay tables exist. The following tracked artifacts were read with `pyarrow.parquet.ParquetFile`; they are schema references only and are not benchmark inputs.

- `demo_data/predictions.parquet`: `protein_id`, `wt`, `mut`, `rank_class`, `mechanism_flags`, `evidence_text`, `confidence`, `ddg_confidence`, `tier`, and `esm_model` are large_string; `position` is int64; `ddg_pred`, `p_impact`, and `esm_llr` are double. The manifest marks this bundle as `DEMO - NOT REAL`.
- `reports/PTEN_production_predictions.parquet` and `reports/PTEN_production_predictions_sklearn191_lgbm470.parquet`: `protein_id`, `wt`, `mut`, `rank_class`, `mechanism_flags`, `evidence_text`, `confidence`, `ddg_confidence`, `tier`, and `esm_model` are string; `position` is int64; `ddg_pred` and `p_impact` are double.
- The following five files share the full BIO-2 schema: `releases/BIO2_PTEN_v1/PTEN_BIO2_mechanism_extension_confidence_corrected.parquet`, `reports/PTEN_BIO2_mechanism_extension.parquet`, `reports/PTEN_BIO2_mechanism_extension_confidence_corrected.parquet`, `reports/PTEN_dashboard_data/predictions.parquet`, and the row fields below up to `rsasa_above_1` from `reports/PTEN_integrated_predictions_BIO2.parquet`. For the four full-schema files: `protein_id`, `wt`, `mut`, `rank_class`, `mechanism_flags`, `evidence_text`, `confidence`, `ddg_confidence`, `tier`, `esm_model`, `ss8`, `ss3`, `domain_annotations`, `region_annotations`, `motif_annotations`, `bio2_context`, `bio2_mechanism_hypotheses`, `bio2_evidence_quality`, and `bio2_mechanism_evidence` are string; `position`, `n_contacts_8A`, `is_active_site`, `is_binding_site`, `is_metal`, `is_dna_binding`, `is_disulfide`, and `is_interface` are int64; `ddg_pred`, `p_impact`, `rsasa`, `sasa_abs`, `plddt`, `cons_entropy`, `cons_weighted`, `gap_frac`, and `n_eff` are double; `dist_to_nearest_site` is null; `low_plddt_50`, `low_plddt_70`, `low_n_eff`, `ss8_unassigned`, and `rsasa_above_1` are bool.
- `reports/PTEN_integrated_predictions_BIO2.parquet` has the same common fields and types as the full BIO-2 schema but ends at `rsasa_above_1`; it does not contain the four `bio2_*` text columns listed above. These Parquet files are prediction/report artifacts, not loop feature/label tables.

## Existing data and model conventions

- Mutation key is `(protein_id, position, wt, mut)`; positions are 1-based; the canonical alphabet is `ACDEFGHIKLMNPQRSTVWY`; complete single-substitution pools contain 19 substitutions per sequence position.
- Project stability sign is positive = destabilizing. The `p_impact` direction is a provisional pooled DMS-derived class and can differ by assay; the Lab Loop will infer the assay/anchor relation from observations instead of treating it as resolved.
- The checked-in frozen metadata and model cards describe frozen Tier-1 models; no model files or thresholds were edited for this task.

## Verification sources

This map is based on the checked-in `README.md`, config, source schema/feature/mutation modules, app tab declarations, data/model cards, model JSON metadata, package/test/script/config directory listings, and the pyarrow schema inspection recorded in ignored `logs/loop_phase0_*` outputs. The demo parquet was inspected only for schema and never used for a benchmark.

## R0 resume update — supplied real data

The Phase 0 map above described the checkout before the user supplied the external data root. The verified local data is now at `/Users/parthsrivastava/Developer/xynapse-ai/data/processed/`; it is outside this Git checkout. Its actual Parquet columns, dtypes, row counts, file hashes, assay overlaps, and held-out feature/label intersections are recorded in `DATA_INVENTORY.json` and rendered in `DATA_INVENTORY.md`. The case-study predictions cover P04637 and P60484. Held-out labels and features are available, but frozen predictions for those proteins are not present in the supplied `predictions.parquet` yet.

Predictions are computational hypotheses, not experimental findings.
