import pandas as pd

from app.app import load_or_create_accession_predictions


def test_prediction_workspace_loads_cached_unregistered_accession(tmp_path):
    accession = "Q9H3D4"
    prediction_path = (
        tmp_path / "processed" / "lab_loop_accessions" / accession / "predictions.parquet"
    )
    prediction_path.parent.mkdir(parents=True)
    pd.DataFrame([{
        "protein_id": accession,
        "position": 1,
        "wt": "M",
        "mut": "A",
        "ddg_pred": 0.1,
        "p_impact": 0.2,
        "rank_class": "uncertain",
        "mechanism_flags": "",
        "evidence_text": "",
        "tier": "tier1",
        "esm_model": "dev",
    }]).to_parquet(prediction_path, index=False)

    frame, loaded_path, is_demo = load_or_create_accession_predictions(tmp_path, accession)

    assert loaded_path == prediction_path
    assert not is_demo
    assert frame["protein_id"].tolist() == [accession]


def test_prediction_workspace_loads_committed_accession_release(tmp_path):
    accession = "Q9H3D4"
    prediction_path = (
        tmp_path / "releases" / "generated_accessions" / accession / "predictions.parquet"
    )
    prediction_path.parent.mkdir(parents=True)
    pd.DataFrame([{
        "protein_id": accession,
        "position": 1,
        "wt": "M",
        "mut": "A",
        "ddg_pred": 0.1,
        "p_impact": 0.2,
        "rank_class": "uncertain",
        "mechanism_flags": "",
        "evidence_text": "",
        "tier": "tier1",
        "esm_model": "dev",
    }]).to_parquet(prediction_path, index=False)

    frame, loaded_path, is_demo = load_or_create_accession_predictions(tmp_path, accession)

    assert loaded_path == prediction_path
    assert not is_demo
    assert frame["protein_id"].tolist() == [accession]
