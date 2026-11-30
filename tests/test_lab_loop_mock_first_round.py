import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import loop_page
from app.loop_page import _build_synthetic_first_round

ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_first_round_uses_uncertain_candidates_and_stable_placeholders():
    predictions = pd.DataFrame(
        {
            "position": [3, 1, 2, 4],
            "wt": ["A", "C", "D", "E"],
            "mut": ["V", "A", "G", "E"],
            "p_impact": [0.1, 0.49, 0.52, 0.8],
        }
    )

    first = _build_synthetic_first_round(predictions, "Q9H3D4", batch_size=2)
    repeated = _build_synthetic_first_round(predictions, "Q9H3D4", batch_size=2)

    assert first["Mutation"].tolist() == ["C1A", "D2G"]
    assert first.equals(repeated)
    assert first["Mock score (synthetic, not measured)"].between(0, 1).all()


def test_synthetic_first_round_is_restricted_to_tp63_and_tp73():
    predictions = pd.DataFrame(
        {"position": [1], "wt": ["A"], "mut": ["V"], "p_impact": [0.5]}
    )

    with pytest.raises(ValueError, match="No synthetic first-round demo"):
        _build_synthetic_first_round(predictions, "P60484")


@pytest.mark.parametrize("accession", ["Q9H3D4", "O15350"])
def test_lab_loop_renders_and_runs_labeled_synthetic_round(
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
    assert any(element.value == "DEMO - NOT REAL" for element in app.caption)
    button = next(button for button in app.button if button.label == "Run mock first round")
    button.click().run(timeout=60)

    assert not app.exception, [exception.value for exception in app.exception]
    assert any("synthetic illustration only" in element.value for element in app.caption)
    assert len(app.dataframe[0].value) == 5
