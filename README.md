# Xynapse-AI-

<!-- XYNAPSE-ML:BEGIN -->
## Xynapse AI | single-substitution effect predictions

> **Predictions are computational hypotheses, not experimental findings.**

Xynapse AI estimates two mutation-level quantities for a single amino-acid substitution in a protein sequence:

1. **Stability:** `ddg_pred`, a regression estimate in kcal/mol. The project convention is **positive = predicted destabilization** and negative = predicted stabilization.
2. **Function impact:** `p_impact`, the calibrated model probability for the project’s DMS-derived *damaging* class. It is not a clinical pathogenicity probability and must be interpreted with the assay-direction caveat below.

The system also assigns a rule-based rank class and, when source annotations are available, evidence-linked mechanism hints. These outputs are computational prioritization aids—not experimental measurements, diagnoses, or causal conclusions.

### Release snapshot

- **Sequence model:** `facebook/esm2_t12_35M_UR50D` (`esm2_t12_35M`). This project release uses the 35M model; it does not run the 650M model.
- **Available model tier:** Tier 1. No Tier-2 model is available because sufficiently complete, sequence-matched annotation tables were not available for the required training cohort.
- **Dashboard prediction sources:** the protein selector is populated from `configs/protein_registry.json` and discovered prediction files. The current local sources include PTEN (`P60484`), TP53 (`P04637`), TP63, and TP73; source paths, aliases, and identifier handling are documented in [`docs/dashboard_data_registry.md`](docs/dashboard_data_registry.md).
- **Training cohort:** stability: 52 proteins / 45,411 rows; function: 26 proteins / 71,962 rows. The longest stability training sequence is 72 aa; the longest function training sequence is 465 aa. Sources: [`models/esm2_t12_35M/stability_tier1.json`](models/esm2_t12_35M/stability_tier1.json), [`models/esm2_t12_35M/function_tier1.json`](models/esm2_t12_35M/function_tier1.json).

## Scientific and computational workflow

```mermaid
flowchart TD
    A[Curated sequences and substitution assays] --> B[Label checks and sequence numbering]
    B --> C[MMseqs2 cluster-aware data splits]
    C --> D[ESM-2 35M and Tier-1 mutation features]
    D --> E[Grouped cross-validation and model fitting]
    E --> F[OOF-derived thresholds and frozen model bundle]
    F --> G[Mutation predictions and rule-based evidence]
    G --> H[Cached-Parquet Streamlit dashboard]
```

**Mutation keys and positions.** A mutation row is keyed by `(protein_id, position, wt, mut)`. Positions are 1-based. Only single substitutions are modeled; each canonical residue has 19 alternative amino acids. Protein-level outputs therefore contain `19 × sequence_length` rows when the sequence is canonical and the prediction table is complete.

**Stability labels.** The source stability convention assigns positive ΔΔG to stabilizing substitutions. The project converts it to the declared project direction using `ddg_project = deltaG_wt - deltaG_mut`, so positive project ddG means destabilizing. Reliable observations use the documented confidence-interval and dynamic-range filters; the domain WT reference is the median of reliable WT rows. Exact source quotes, parsing, numbering and reliability evidence are in [`docs/data_cards/megascale.md`](docs/data_cards/megascale.md) and [`docs/label_definitions.md`](docs/label_definitions.md).

**Function labels—and a material caveat.** Function targets come from ProteinGym DMS assay binary labels. Raw assay scores are kept assay-specific; one assay is selected per target sequence, and ClinVar labels are reserved for external evaluation rather than model training. The ESM direction pre-check covered five assays; the assay correlations had mixed signs (three positive, two negative; pooled mean Spearman `+0.12184444578563125`). The owner authorized using the pooled orientation provisionally: source binary label 1 is mapped to project damaging label 0, and source 0 to project damaging label 1. **The direction is unresolved at the individual-assay level.** Consequently, `p_impact` is a model probability for this provisional pooled target—not a universal measure of protein function or clinical risk. Evidence and the explicit decision are documented in [`docs/data_cards/proteingym.md`](docs/data_cards/proteingym.md), [`reports/tables/proteingym_direction_precheck.csv`](reports/tables/proteingym_direction_precheck.csv), and [`docs/label_definitions.md`](docs/label_definitions.md).

**Leakage control and evaluation.** Proteins are grouped by MMseqs2 sequence clusters (identity 0.30, coverage 0.80); related case-study and external-test clusters are excluded from model training. Model selection and reported out-of-fold (OOF) estimates use grouped folds. The held-out cluster and ClinVar evaluations were each recorded once after the freeze; they were not used to retune the models. Split evidence is in [`docs/data_cards/splits.md`](docs/data_cards/splits.md); all saved results and caveats are collected in the [final report](reports/FINAL_REPORT.md).

## Features and models

Both models use the same frozen Tier-1 feature inventory: ESM-2 mutation likelihood-ratio and wild-type/mutant log-probability features; BLOSUM62; hydropathy, volume and charge deltas; per-position mean/minimum ESM LLR; relative sequence position; and categorical wild-type and mutant amino acids. The saved model metadata lists the exact feature order and category handling.

- **Stability:** LightGBM regression, trained on the reliability-filtered single-substitution labels. Grouped OOF results for the selected Tier-1 model: Spearman `0.480236`, Pearson `0.545774`, RMSE `0.823110` kcal/mol (52 proteins). The one-time held-out cluster result: Spearman `0.452339`, Pearson `0.557175`, RMSE `0.858766` kcal/mol (8 proteins; 7,390 rows).
- **Function:** LightGBM binary classification with isotonic calibration selected by grouped cross-fitted Brier score. Grouped calibrated OOF results: AUROC `0.642153`, AUPRC `0.599067`, MCC `0.276048` (26 proteins). The one-time held-out cluster result: AUROC `0.757075`, AUPRC `0.654022`, MCC `0.379725` (4 proteins; 4,815 rows).
- **External ClinVar set:** 646 variants across PTEN and TP53; the saved one-time result is AUROC `0.869244`, AUPRC `0.947390`, MCC `0.335855`. This set is narrow in gene coverage and class balance; it does not resolve the DMS label-direction caveat.

These metrics describe the specific saved partitions and labels above. They should not be generalized to unrepresented proteins, assay phenotypes, or clinical use. Per-assay results and comparison baselines are in [`reports/tables/phase_08_test_evaluation_summary.json`](reports/tables/phase_08_test_evaluation_summary.json); model cards: [`stability`](docs/model_cards/stability_tier1.md) and [`function`](docs/model_cards/function_tier1.md).

## Ranking and evidence semantics

Frozen OOF-derived thresholds are recorded in [`configs/config.yaml`](configs/config.yaml) and [`reports/tables/threshold_evidence.csv`](reports/tables/threshold_evidence.csv). The damaging ddG cutoff is `0.6763490078708566` kcal/mol; the high-impact probability cutoff is `0.5874781534295241`. `p_impact_low` is null because no OOF cutoff met the configured negative-predictive-value target. As a result, this release cannot assign the **tolerated** or **potentially beneficial (hypothesis)** classes; applicable rows are ranked **potentially damaging** or **uncertain**. “Potentially beneficial” is, by definition, only a hypothesis of predicted stabilization with function preservation.

Mechanism flags are deterministic rules applied only when the relevant annotation columns exist—for example, an annotated catalytic/binding site at high predicted impact, or a buried destabilizing substitution when relative solvent accessibility is available. Missing annotations do not establish that a mechanism is absent. `evidence_text` uses fixed templates populated from row values; it does not use an LLM or generate free-form biological explanations. Review [`docs/limitations.md`](docs/limitations.md) before interpreting any mechanism hint.

## Run the dashboard

Python 3.12 is the documented runtime. From the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app/app.py
```

There is one dashboard entry point: `app/app.py`. Start on the Choose protein page and enter a UniProt accession; the Prediction Workspace and Lab Loop use that selection. PTEN (`P60484`) and TP53 (`P04637`) predictions are bundled in `processed/predictions.parquet`, and the PTEN release is available through the protein registry. TP63 (`Q9H3D4`) and TP73 (`O15350`) predictions are bundled under `releases/generated_accessions/`; these checked-in tables are used directly instead of triggering live ESM inference, and their Lab Loop uses published MaveDB SAM-domain scores bundled in `demo_data/`. Missing or unreadable prediction files are reported explicitly; the dashboard example-prediction fallback is visibly labeled if used. Deployment details are documented in [`docs/DEPLOY.md`](docs/DEPLOY.md).

The Lab Loop uses the repository's `processed/` tables by default or a verified custom root configured with `XYNAPSE_DATA_ROOT`. Its measured-data replay workflows use bundled, checksum-verified assay sources.

### TP63/TP73 measured DMS walkthrough

TP63 and TP73 Lab Loop measurements come from MaveDB Domainome 1.0 score sets `urn:mavedb:00001112-a-1` and `urn:mavedb:00001113-a-1` (Beltran et al., 2024, bioRxiv:2024.04.26.591310). These are yeast DHFR protein-fragment complementation assays scored with DiMSum v1.2.11. The bundled CSVs and SHA-256/source metadata are in `demo_data/`; the loader accepts only finite missense scores, verifies reference residues against the generated full-length prediction tables, and maps the domain-relative HGVS positions to canonical coordinates using offsets +544 (TP63, positions 545–610) and +486 (TP73, positions 487–549). It loads 1,244 scored TP63 missense variants and 1,160 TP73 scored missense variants. The displayed `value` is the published domain-normalized MaveDB `score` (wild type = 0), not a model-derived value. Scores cover the SAM domain only; recommendation ranking uses the separate computational ddG predictions.

The workspace brings together prediction summaries, stability/function-impact plots, mutation and residue filters, CSV downloads, confidence/evidence fields, BIO-2 context and mechanism hypotheses, BIO-1 assay-direction/performance and validation tables, and the full case-study/release reports. The optional AlphaFold view is display-only: it may retrieve a structure from the documented host and colors its per-residue display field with prediction-derived values; this is not experimental structural evidence. Prediction outputs are computational hypotheses; bundled MaveDB scores are measured assay data.

For a local PTEN Lab Loop walkthrough, see the [showcase brief](docs/loop/SHOWCASE_BRIEF.md). Its DMS oracle is a retrospective database replay, not a wet-lab experiment.

## Run inference (requires the matching model package)

The repository includes the compact three-file teammate handoff and the complete frozen model bundle under `models/esm2_t12_35M_handoff/`. Raw/processed research tables and ESM-2 weights are not bundled. To run inference, unpack the production bundle into `models/`, verify its checksum and frozen inventory as described in [`docs/SHARING_ARTIFACTS.md`](docs/SHARING_ARTIFACTS.md), and ensure the configured ESM-2 weights are available. Then, from the repository root:

```sh
PYTHONPATH=src python -m xynapse.pipeline \
  --uniprot P60484 \
  --esm-model dev \
  --out /path/to/prediction-output
```

The pipeline uses a cached verified sequence when available or retrieves a UniProt FASTA record, scores all single substitutions with the configured ESM-2 35M model, builds Tier-1 features, applies the frozen model bundle and thresholds, and writes `predictions.parquet`, `features_tier1.parquet`, and `pipeline_summary.json` under the selected output directory. It refuses a missing or hash-mismatched frozen artifact. Replace `P60484` with a verified UniProt accession; do not infer accession mappings from names alone.

## Reproduce and inspect project artifacts

```sh
python -m pytest -q
python scripts/validate_tables.py
python scripts/leakage_audit.py
python scripts/claims_audit.py
python scripts/make_reports.py
```

`make_reports.py` rebuilds derived reports/model cards from saved local outputs. It does not reacquire raw sources or rerun the frozen one-time evaluations. The full final verification command is `python scripts/verify_all.py --repo ../xynapse-shared` when using the documented sibling shared-clone layout; it includes tests, table checks, audits, frozen-hash checks, pipeline reproduction, dashboard tests, staged-file checks and a clean-clone test.

## Data, model artifacts and reproducibility

Dataset acquisition, exact source URLs, retrieval dates, checksums, inspected columns, filters and unresolved items are recorded in [`docs/data_cards/`](docs/data_cards/). The label definitions and sign conventions are described in [`docs/label_definitions.md`](docs/label_definitions.md). Research raw datasets, complete processed tables, and OOF files are generally not committed; the CC0 MaveDB score sets used for the TP63/TP73 walkthrough are the documented exception. The compact teammate handoff and full frozen model bundle are committed under `models/esm2_t12_35M_handoff/`; checksums are recorded in `reports/model_artifact_bundle.json`. The handoff contains `stability_tier1.joblib`, `function_tier1.joblib`, and `function_logistic_tier1.joblib`, plus a ZIP of those files. The full bundle contains the canonical frozen inventory and standalone production isotonic calibrator but not ESM-2 weights or training data. Run `python scripts/package_model_artifacts.py` to verify and rebuild the local bundles. In the canonical frozen directory, `function_logistic_tier1.joblib` is an auxiliary comparison baseline. In the separate teammate handoff, the same filename is a Platt/logistic probability calibrator fit on saved grouped OOF scores. Production selects isotonic calibration, embedded in `function_tier1.joblib`; do not copy the teammate handoff over the canonical frozen directory. The tracked demo bundle contains dashboard example predictions, small display structures, and the separately documented MaveDB score CSVs; it does not contain model weights. See [`docs/SHARING_ARTIFACTS.md`](docs/SHARING_ARTIFACTS.md) for artifact packaging/sharing guidance and [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md) for the release inventory, recorded metrics, thresholds and caveats.

## Important limitations

- The function-label direction is provisional because assay-level signs disagreed in the pre-check. Function scores require assay-aware interpretation.
- Stability training sequences are short (maximum 72 aa); ddG predictions for longer proteins are extrapolations and receive low ddG confidence under the project rule.
- The dashboard can display the current PTEN, TP53, TP63, and TP73 prediction files, but these four files do not constitute a broad protein panel. Model case-study and ClinVar evaluation coverage remains limited to PTEN and TP53.
- No Tier-2 model exists. Current predictions are Tier 1; teammate annotations are incomplete, PTEN evolutionary data are low-diversity, and `msa_logodds` is unavailable.
- The frozen low-impact threshold is null, so tolerated and beneficial-hypothesis assignments are disabled in this release.
- ESM-2 pre-training may include sequences related to proteins used here. Labels are split by sequence cluster, but pre-training exposure is not excluded.
- AlphaFold views and annotation-derived mechanism flags are computational/display context, not experimental evidence. Missing annotation is not evidence of biological absence.

For full detail, see [`docs/limitations.md`](docs/limitations.md), [`docs/label_definitions.md`](docs/label_definitions.md), the two model cards, and the per-dataset cards. Release branch and immutable tags are recorded in [`reports/release.json`](reports/release.json).

**Predictions are computational hypotheses, not experimental findings.**
<!-- XYNAPSE-ML:END -->
<!-- LOOP:BEGIN -->

## Lab Loop: real-data results

The Lab Loop proposes assay-specific variants using a Bayesian adapter over frozen Tier-1 outputs. Results below come from the registered held-out DMS evaluation; DMS labels act as a simulated query oracle, not a wet-lab experiment.

| Target | Adaptive full vs random (W/T/L) | Adaptive full vs favorable oracle-sign zero-shot (W/T/L) | Cross-assay status |
|---|---:|---:|---|
| Function | 2/0/0 | 1/0/1 | descriptive only |
| Stability | 4/0/0 | 0/0/4 | descriptive only |

Held-out assays: `2MXD.pdb`, `GLPA_HUMAN_Elazar_2016`, `HHH_rd2_0090.pdb`, `IF1_ECOLI_Kelsic_2016`, `XX|run7_0974_0003.pdb`, `r11_80_TrROS_Hall.pdb`. These comparisons are descriptive only at the available assay counts; no superiority headline claim is made.

See [`reports/loop/LOOP_REPORT.md`](reports/loop/LOOP_REPORT.md) for per-assay EF@B, uncertainty intervals, sign-flip analysis, empirical calibration and limitations. Exact data IDs and checksums are recorded in `reports/loop/aggregated.json` and [`docs/loop/DATA_INVENTORY.md`](docs/loop/DATA_INVENTORY.md).

Predictions are computational hypotheses, not experimental findings.

<!-- LOOP:END -->
