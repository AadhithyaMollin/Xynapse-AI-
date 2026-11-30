import shutil
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.app import load_or_create_accession_predictions

ROOT = Path(__file__).resolve().parents[1]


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


@pytest.mark.parametrize("accession", ["Q9H3D4", "O15350"])
def test_prediction_workspace_prefers_committed_accession_release_over_processed_copy(
    accession, tmp_path
):
    source_path = ROOT / "releases/generated_accessions" / accession / "predictions.parquet"
    source_predictions = pd.read_parquet(
        source_path, columns=["position", "wt", "mut", "ddg_pred"]
    )
    candidate = source_predictions.iloc[0]
    processed_path = tmp_path / "processed" / "predictions.parquet"
    processed_path.parent.mkdir(parents=True)
    pd.DataFrame([{
        "protein_id": accession, "position": candidate.position,
        "wt": candidate.wt, "mut": candidate.mut, "ddg_pred": 9.0,
    }]).to_parquet(processed_path, index=False)
    release_path = (
        tmp_path / "releases" / "generated_accessions" / accession / "predictions.parquet"
    )
    release_path.parent.mkdir(parents=True)
    shutil.copyfile(source_path, release_path)
    source_features = source_path.parent / "features_tier1.parquet"
    shutil.copyfile(source_features, release_path.parent / source_features.name)

    frame, loaded_path, is_demo = load_or_create_accession_predictions(tmp_path, accession)

    assert loaded_path == release_path
    assert not is_demo
    observed_ddg = frame.loc[
        frame["position"].eq(candidate.position)
        & frame["wt"].eq(candidate.wt)
        & frame["mut"].eq(candidate.mut),
        "ddg_pred",
    ].item()
    assert observed_ddg == candidate.ddg_pred


def test_quarantined_release_caption_is_not_shown_for_generated_accessions():
    for accession in ("Q9H3D4", "O15350"):
        app = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=90).run()
        app.text_input[0].set_value(accession)
        app.button[0].click().run()

        assert not app.exception
        visible_captions = "\n".join(item.value for item in app.caption)
        assert "quarantined" not in visible_captions.casefold()
        assert any(
            metric.label == "UniProt accession" and metric.value == accession
            for metric in app.metric
        )
