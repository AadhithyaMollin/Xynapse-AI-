import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import loop_page
from app.loop_page import _build_calculated_score_batch, _build_calculated_score_pool

ROOT = Path(__file__).resolve().parents[1]


def test_calculated_score_pool_uses_negated_ddg_and_reproducible_gaussian_noise():
    predictions = pd.DataFrame(
        {
            "position": [3, 1, 2, 4],
            "wt": ["A", "C", "D", "E"],
            "mut": ["V", "A", "G", "E"],
            "ddg_pred": [0.2, -0.1, 1.0, 0.0],
            "p_impact": [0.1, 0.49, 0.52, 0.8],
        }
    )

    first = _build_calculated_score_pool(predictions, "Q9H3D4")
    repeated = _build_calculated_score_pool(predictions, "Q9H3D4")
    seed_material = b"xynapse-calculated-score-v1:Q9H3D4"
    seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big")
    noise = np.random.default_rng(seed).normal(0.0, 0.35, size=3)
    expected_values = -np.array([-0.1, 1.0, 0.2]) + noise

    assert first["Mutation"].tolist() == ["C1A", "D2G", "A3V"]
    assert first.equals(repeated)
    assert np.allclose(first["value"], expected_values)
    max_batch = _build_calculated_score_batch(
        first, batch_size=2, objective="maximize"
    )
    min_batch = _build_calculated_score_batch(
        first, batch_size=2, objective="minimize"
    )
    assert max_batch["Mutation"].tolist() == ["C1A", "A3V"]
    assert min_batch["Mutation"].tolist() == ["D2G", "A3V"]


def test_calculated_score_profile_is_restricted_to_tp63_and_tp73():
    predictions = pd.DataFrame(
        {
            "position": [1], "wt": ["A"], "mut": ["V"],
            "ddg_pred": [0.1], "p_impact": [0.5],
        }
    )

    with pytest.raises(ValueError, match="No calculated score profile"):
        _build_calculated_score_pool(predictions, "P60484")


@pytest.mark.parametrize("accession", ["Q9H3D4", "O15350"])
def test_lab_loop_renders_and_runs_calculated_workflow(
    accession, monkeypatch, tmp_path
):
    monkeypatch.setenv("XYNAPSE_DATA_ROOT", str(tmp_path / "missing-data"))
    monkeypatch.setitem(sys.modules, "loop_page", loop_page)
    monkeypatch.setattr(
        loop_page,
        "load_alpha_fold_pdb",
        lambda _accession, _cache_dir: (None, "Structure test skipped"),
    )
    app = AppTest.from_file(str(ROOT / "app/pages/2_lab_loop.py"))
    app.session_state["selected_protein"] = accession
    app.run(timeout=60)

    assert not app.exception, [exception.value for exception in app.exception]
    assert any("CALCULATED SCORES" in element.value for element in app.success)
    assert {element.label for element in app.selectbox} >= {
        "Target", "Assay scenario", "Assay objective",
    }
    assert not any("DEMO - NOT REAL" in element.value for element in app.caption)
    assert not any(
        "SIMULATED" in element.value
        for element in [*app.caption, *app.info, *app.success]
    )
    expected_count = 12920 if accession == "Q9H3D4" else 12084
    assert any(
        f"Candidate variants: {expected_count:,}" in element.value
        for element in app.caption
    )
    button = next(
        button for button in app.button if button.label == "Start or reset calculated-score session"
    )
    button.click().run(timeout=60)

    assert not app.exception, [exception.value for exception in app.exception]
    button = next(button for button in app.button if button.label == "Propose next experiments")
    button.click().run(timeout=60)

    assert not app.exception, [exception.value for exception in app.exception]
    batch = next(
        element.value for element in app.dataframe
        if "value" in element.value.columns
    )
    assert not batch.empty
