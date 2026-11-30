# Real held-out benchmark preregistration

This split and objective mapping is frozen before any held-out frozen predictions are materialized and before any real benchmark outcome is computed. PTEN and TP53 case-study assays are listed in `configs/loop.yaml` as `demo_only`; they are never part of dev/test evaluation.

Pre-registration commit: `8f166fd61ba7ac5a3ae624f1c39692975c76221f`

## Assignment rule

For each target separately, sort the recorded held-out protein IDs by the ascending hexadecimal SHA-256 digest of the UTF-8 protein ID. Assign the first floor-half to `dev` and the remainder to `test`. The exact machine-readable assignments below are also validated against the frozen config and inventory by `tests/loop/test_preregistration.py`.

The objective is `maximize` for each declared measured assay value. For stability, the project data card defines positive `ddg` as destabilizing; for function, the registered measurement is `score_norm`. The objective specifies assay-value utility only and does not prescribe or assume the anchor-to-assay relation sign.

The function test cohort does not meet the predeclared minimum for claim-grade across-assay statistics under this assignment and will be reported as descriptive only. The stability test cohort meets that assay-count threshold. The test split will be evaluated once; only the declared dev grid may be used for dev selection.

No held-out measurement values or benchmark outcomes were examined to select proteins, assays, assignments, objectives, or candidate configurations. Frozen cohort membership and label-table checksums are recorded in `DATA_INVENTORY.json`; the exact data-card and archive provenance is in `DATA_INVENTORY.md`.

<!-- LOOP:PREREG:BEGIN -->
{
  "schema_version": 1,
  "split_rule": "within each target, sort by ascending SHA-256 hex of UTF-8 protein_id; first floor-half dev, remainder test",
  "assignments": [
    {"protein_id": "NUD15_HUMAN_Suiter_2020", "target": "function", "assay_id": "NUD15_HUMAN_Suiter_2020", "split": "dev", "objective": "maximize"},
    {"protein_id": "LYAM1_HUMAN_Elazar_2016", "target": "function", "assay_id": "LYAM1_HUMAN_Elazar_2016", "split": "dev", "objective": "maximize"},
    {"protein_id": "IF1_ECOLI_Kelsic_2016", "target": "function", "assay_id": "IF1_ECOLI_Kelsic_2016", "split": "test", "objective": "maximize"},
    {"protein_id": "GLPA_HUMAN_Elazar_2016", "target": "function", "assay_id": "GLPA_HUMAN_Elazar_2016", "split": "test", "objective": "maximize"},
    {"protein_id": "v2_2KIS.pdb", "target": "stability", "assay_id": "v2_2KIS.pdb", "split": "dev", "objective": "maximize"},
    {"protein_id": "2KVV.pdb", "target": "stability", "assay_id": "2KVV.pdb", "split": "dev", "objective": "maximize"},
    {"protein_id": "EEHEE_rd2_0770.pdb", "target": "stability", "assay_id": "EEHEE_rd2_0770.pdb", "split": "dev", "objective": "maximize"},
    {"protein_id": "1H8K.pdb_R44S", "target": "stability", "assay_id": "1H8K.pdb_R44S", "split": "dev", "objective": "maximize"},
    {"protein_id": "HHH_rd2_0090.pdb", "target": "stability", "assay_id": "HHH_rd2_0090.pdb", "split": "test", "objective": "maximize"},
    {"protein_id": "2MXD.pdb", "target": "stability", "assay_id": "2MXD.pdb", "split": "test", "objective": "maximize"},
    {"protein_id": "XX|run7_0974_0003.pdb", "target": "stability", "assay_id": "XX|run7_0974_0003.pdb", "split": "test", "objective": "maximize"},
    {"protein_id": "r11_80_TrROS_Hall.pdb", "target": "stability", "assay_id": "r11_80_TrROS_Hall.pdb", "split": "test", "objective": "maximize"}
  ]
}
<!-- LOOP:PREREG:END -->

Predictions are computational hypotheses, not experimental findings.
