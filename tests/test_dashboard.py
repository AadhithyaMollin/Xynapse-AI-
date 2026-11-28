from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.app import (
    DISCLAIMER,
    BIO2_PREDICTIONS,
    BIO2_RELEASE,
    BIO1_TABLES,
    csv_bytes,
    discover_prediction_sources,
    load_pipeline_summary,
    load_prediction_bundle,
    verify_bio2_release,
)

ROOT = Path(__file__).resolve().parents[1]


def _prediction_frame() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "protein_id": "P60484", "position": 1, "wt": "M", "mut": "A",
            "ddg_pred": 0.9, "p_impact": 0.8, "rank_class": "potentially damaging",
            "mechanism_flags": "folding_stability", "evidence_text": "Buried residue hypothesis",
            "confidence": "medium", "ddg_confidence": "low", "tier": "tier1",
            "esm_model": "facebook/esm2_t12_35M_UR50D", "esm_llr": -2.4,
            "bio2_context": "phosphatase_domain", "bio2_mechanism_hypotheses": "folding_stability",
            "bio2_evidence_quality": "no_flagged_quality_issue", "bio2_mechanism_evidence": "Buried and destabilizing",
            "domain_annotations": "Phosphatase tensin-type", "region_annotations": "",
            "motif_annotations": "", "plddt": 90.0, "rsasa": 0.1, "n_contacts_8A": 10,
            "n_eff": 5.0, "report_priority_score": 2.1,
        },
        {
            "protein_id": "P60484", "position": 1, "wt": "M", "mut": "C",
            "ddg_pred": 0.1, "p_impact": 0.2, "rank_class": "uncertain",
            "mechanism_flags": "", "evidence_text": "No strong evidence",
            "confidence": "low", "ddg_confidence": "low", "tier": "tier1",
            "esm_model": "facebook/esm2_t12_35M_UR50D", "esm_llr": -1.1,
            "bio2_context": "phosphatase_domain", "bio2_mechanism_hypotheses": "",
            "bio2_evidence_quality": "limited", "bio2_mechanism_evidence": "",
            "domain_annotations": "Phosphatase tensin-type", "region_annotations": "",
            "motif_annotations": "", "plddt": 90.0, "rsasa": 0.1, "n_contacts_8A": 10,
            "n_eff": 5.0, "report_priority_score": 0.3,
        },
    ])


def _write_project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    release = project / BIO2_RELEASE
    reports = project / "reports"
    demo = project / "demo_data"
    release.mkdir(parents=True)
    reports.mkdir(parents=True)
    demo.mkdir(parents=True)

    predictions = _prediction_frame()
    prediction_path = release / BIO2_PREDICTIONS
    predictions.to_parquet(prediction_path, index=False)
    ranking_path = release / "PTEN_Xynapse_ranked_mutations.csv"
    predictions.assign(high_functional_impact=[True, False], predicted_destabilizing=[True, False],
                       combined_candidate=[True, False]).to_csv(ranking_path, index=False)
    positions_path = release / "PTEN_position_level_ranking.csv"
    pd.DataFrame({
        "position": [1], "wt": ["M"], "domain_annotations": ["Phosphatase tensin-type"],
        "mean_ddg": [0.5], "max_ddg": [0.9], "min_ddg": [0.1], "mean_impact": [0.5],
        "max_impact": [0.8], "high_impact_substitutions": [1], "destabilizing_substitutions": [1],
        "rsasa": [0.1], "plddt": [90.0], "contacts": [10], "conservation": [0.5],
        "structural_support": [True],
    }).to_csv(positions_path, index=False)
    report_path = release / "PTEN_Xynapse_Mutation_Interpretation_Report.md"
    report_path.write_text("# BIO-2 PTEN report\n\nComputational hypotheses only.\n", encoding="utf-8")

    artifacts = {}
    for path in (prediction_path, ranking_path, positions_path, report_path):
        artifacts[path.name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size_bytes": path.stat().st_size,
        }
    (release / "BIO2_manifest.json").write_text(json.dumps({
        "release": "BIO2_PTEN_v1", "protein": "PTEN", "uniprot": "P60484", "artifacts": artifacts,
    }), encoding="utf-8")

    predictions.to_parquet(demo / "predictions.parquet", index=False)
    processed = project / "data/processed"
    processed.mkdir(parents=True)
    pd.DataFrame({"protein_id": ["P60484"], "uniprot_id": ["P60484"], "sequence": ["M"]}).to_parquet(
        processed / "proteins.parquet", index=False
    )
    (reports / "model_artifact_bundle.json").write_text(json.dumps({
        "thresholds": {"ddg_damaging": 0.676349007871, "p_impact_high": 0.58747815343},
    }), encoding="utf-8")
    performance = pd.DataFrame({
        "Assay": ["Matreyek", "Mighell"], "Total_variants": [5, 7],
        "Accuracy": [0.6, 0.8], "Balanced_accuracy": [0.6, 0.7],
        "Precision": [0.7, 0.8], "Recall": [0.4, 0.6], "F1_score": [0.5, 0.7],
        "AUROC": [0.68, 0.82], "AUPRC": [0.66, 0.69], "Brier_score": [0.23, 0.17],
    })
    for title, filename in BIO1_TABLES.items():
        path = reports / filename
        if title == "Assay performance":
            performance.to_csv(path, index=False)
        else:
            pd.DataFrame({"Test": [title], "Result": ["PASS"]}).to_csv(path, index=False)
    for relative in (
        Path("BIO1_FINAL_REPORT.md"), Path("BIO1_PROGRESS.md"),
        Path("PTEN_Xynapse_Mutation_Interpretation_Report.md"),
        Path("case_studies/PTEN_P60484_case_study.md"), Path("case_studies/TP53_P04637_case_study.md"),
    ):
        path = reports / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {relative.stem}\n\nReport content.\n", encoding="utf-8")
    (project / "docs").mkdir()
    (project / "docs/limitations.md").write_text("# Limitations\n\nComputational hypotheses only.\n", encoding="utf-8")
    return project


def test_app_renders_single_integrated_workspace_with_bio1_and_bio2(tmp_path, monkeypatch):
    project = _write_project(tmp_path)
    monkeypatch.setenv("XYNAPSE_PROJECT_ROOT", str(project))
    monkeypatch.delenv("XYNAPSE_DATA_DIR", raising=False)

    app = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=30).run()

    assert not app.exception
    assert any(DISCLAIMER in warning.value for warning in app.warning)
    assert len(app.tabs) == 5
    assert [tab.label for tab in app.tabs] == [
        "Overview", "Mutation explorer", "BIO-2 · PTEN", "BIO-1 · Evidence", "Reports & methods",
    ]
    assert any(widget.label == "Prediction dataset" for widget in app.selectbox)
    assert any(widget.label == "Protein" for widget in app.selectbox)
    assert any(widget.label == "Heatmap metric" for widget in app.selectbox)
    assert any("BIO-2 release files match" in success.value for success in app.success)
    assert any(metric.label == "High impact" and metric.value == "1" for metric in app.metric)
    assert len(app.get("plotly_chart")) >= 3
    assert len(app.get("download_button")) >= 8
    all_fields = next(widget for widget in app.checkbox if widget.label == "Show every available protein, mutation, feature, and evidence field")
    all_fields.set_value(True).run()
    assert not app.exception


def test_local_prediction_pipeline_joins_features_and_run_summary(tmp_path):
    output = tmp_path / "pipeline_output"
    output.mkdir()
    predictions = _prediction_frame().drop(columns="esm_llr")
    prediction_path = output / "predictions.parquet"
    predictions.to_parquet(prediction_path, index=False)
    features = predictions[["protein_id", "position", "wt", "mut"]].copy()
    features["esm_llr"] = [-2.4, -1.1]
    features["tier1_extra_feature"] = [0.1, 0.2]
    features.to_parquet(output / "features_tier1.parquet", index=False)
    (output / "pipeline_summary.json").write_text(json.dumps({
        "protein_id": "P60484", "sequence_length": 403, "n_mutations": 2,
        "data_tier": "tier1_only", "sequence_source": "test-fixture",
    }), encoding="utf-8")

    joined = load_prediction_bundle(str(prediction_path))
    summary = load_pipeline_summary(prediction_path)
    assert joined["tier1_extra_feature"].tolist() == [0.1, 0.2]
    assert joined["esm_llr"].tolist() == [-2.4, -1.1]
    assert summary["sequence_length"] == 403


def test_pipeline_feature_key_mismatch_is_reported_instead_of_silently_ignored(tmp_path):
    output = tmp_path / "bad_pipeline_output"
    output.mkdir()
    predictions = _prediction_frame().drop(columns="esm_llr")
    prediction_path = output / "predictions.parquet"
    predictions.to_parquet(prediction_path, index=False)
    features = predictions[["protein_id", "position", "wt", "mut"]].copy()
    features["position"] = 99
    features["esm_llr"] = [-2.4, -1.1]
    features.to_parquet(output / "features_tier1.parquet", index=False)

    with pytest.raises(ValueError, match="do not match"):
        load_prediction_bundle(str(prediction_path))


def test_prediction_sources_default_to_bio2_and_keep_demo_distinct(tmp_path, monkeypatch):
    project = _write_project(tmp_path)
    monkeypatch.delenv("XYNAPSE_DATA_DIR", raising=False)
    sources = discover_prediction_sources(project)
    assert list(sources)[0] == "BIO-2 PTEN · confidence-corrected release"
    assert any("DEMO - NOT REAL" in label and is_demo for label, (_, _, is_demo) in sources.items())


def test_bio2_release_manifest_detects_tampering(tmp_path):
    project = _write_project(tmp_path)
    assert verify_bio2_release(project) == (True, [])
    ranked = project / BIO2_RELEASE / "PTEN_Xynapse_ranked_mutations.csv"
    ranked.write_text(ranked.read_text(encoding="utf-8") + "tampered\n", encoding="utf-8")
    valid, problems = verify_bio2_release(project)
    assert not valid
    assert any("PTEN_Xynapse_ranked_mutations.csv" in problem for problem in problems)


def test_csv_download_payload_round_trips():
    frame = _prediction_frame()
    downloaded = pd.read_csv(BytesIO(csv_bytes(frame)))
    assert len(downloaded) == len(frame)
    assert set(downloaded["rank_class"]) == set(frame["rank_class"])


def test_prediction_counts_use_frozen_thresholds():
    from app.app import prediction_counts

    counts = prediction_counts(_prediction_frame(), {"ddg_damaging": 0.676349007871, "p_impact_high": 0.58747815343})
    assert counts["mutations"] == 2
    assert counts["high_impact"] == 1
    assert counts["destabilizing"] == 1
    assert counts["combined"] == 1


def test_structure_coloring_uses_per_residue_prediction_in_display_b_factor():
    from app.app import color_pdb_by_residue

    pdb_line = "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 50.00           C"
    predictions = pd.DataFrame({"position": [1, 1], "p_impact": [0.6, 0.8]})
    colored, minimum, maximum = color_pdb_by_residue(pdb_line, predictions, "p_impact")
    assert float(colored.splitlines()[0][60:66]) == 0.7
    assert minimum == maximum == 0.7


def test_alphafold_fetch_checks_observed_api_fields_and_caches_structure(tmp_path, monkeypatch):
    import io
    import urllib.request

    from app.app import load_alpha_fold_pdb

    payload = [{"uniprotAccession": "P60484", "uniprotStart": 1,
                "pdbUrl": "https://alphafold.ebi.ac.uk/files/AF-P60484-F1-model_v6.pdb"}]
    responses = [io.BytesIO(json.dumps(payload).encode()), io.BytesIO(b"HEADER    TEST STRUCTURE\nATOM  test\n")]
    for response in responses:
        response.status = 200
        response.headers = {}
        response.__enter__ = lambda self=response: self
        response.__exit__ = lambda *args: False
    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        return responses.pop(0)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    pdb_text, error = load_alpha_fold_pdb("P60484", tmp_path)
    assert error is None
    assert "ATOM  " in pdb_text
    assert len(calls) == 2
    assert (tmp_path / "P60484.pdb").is_file()
    cached, error = load_alpha_fold_pdb("P60484", tmp_path)
    assert error is None and cached == pdb_text
    assert len(calls) == 2
