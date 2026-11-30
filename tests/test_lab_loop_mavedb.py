import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import loop_page
from app.loop_page import _build_mavedb_batch, _build_mavedb_score_pool

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("accession", "expected_rows", "domain_start", "domain_end", "first_variant"),
    [
        ("Q9H3D4", 1244, 545, 610, "p.Thr1Ala"),
        ("O15350", 1160, 487, 549, "p.Tyr1Ala"),
    ],
)
def test_mavedb_scores_map_to_canonical_predictions(
    accession, expected_rows, domain_start, domain_end, first_variant
):
    pool, assay = _build_mavedb_score_pool(ROOT, accession)
    source = pd.read_csv(ROOT / assay["source_file"])
    source_score = source.loc[source["hgvs_pro"].eq(first_variant), "score"].item()
    mapped_score = pool.loc[pool["mavedb_hgvs_pro"].eq(first_variant), "value"].item()

    assert len(pool) == expected_rows
    assert pool["position"].between(domain_start, domain_end).all()
    assert pool["value"].notna().all()
    assert pool["Mutation"].is_unique
    assert mapped_score == pytest.approx(source_score)
    assert set(pool["assay_urn"]) == {assay["urn"]}


@pytest.mark.parametrize("accession", ["Q9H3D4", "O15350"])
def test_mavedb_batches_use_predictions_and_do_not_repeat_variants(accession):
    pool, _ = _build_mavedb_score_pool(ROOT, accession)
    first = _build_mavedb_batch(pool, batch_size=12, objective="maximize")
    excluded = set(
        first[["protein_id", "position", "wt", "mut"]].itertuples(index=False, name=None)
    )
    second = _build_mavedb_batch(
        pool, batch_size=12, objective="maximize", excluded_keys=excluded
    )

    assert len(first) == len(second) == 12
    assert first["ddg_pred"].is_monotonic_increasing
    assert excluded.isdisjoint(
        set(second[["protein_id", "position", "wt", "mut"]].itertuples(index=False, name=None))
    )


@pytest.mark.parametrize("accession", ["Q9H3D4", "O15350"])
def test_lab_loop_renders_and_records_measured_mavedb_outcomes(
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
    assert any("MEASURED DMS DATA" in element.value for element in app.success)
    assert any("SAM domain only" in element.value for element in app.caption)
    assert not any("DEMO - NOT REAL" in element.value for element in app.caption)
    assert not any(
        any(term in element.value.casefold() for term in ("simulated", "calculated scores"))
        for element in [*app.caption, *app.info, *app.success]
    )
    button = next(
        button for button in app.button if button.label == "Start or reset measured-data session"
    )
    button.click().run(timeout=60)

    assert not app.exception, [exception.value for exception in app.exception]
    button = next(button for button in app.button if button.label == "Propose next experiments")
    button.click().run(timeout=60)

    assert not app.exception, [exception.value for exception in app.exception]
    batch = next(
        element.value for element in app.dataframe
        if {"Mutation", "ddg_pred"} <= set(element.value.columns)
    )
    assert not batch.empty
    assert "value" not in batch.columns

    button = next(
        button for button in app.button
        if button.label == "Record measured outcomes · round 1"
    )
    button.click().run(timeout=60)

    assert not app.exception, [exception.value for exception in app.exception]
    measured = next(
        element.value for element in app.dataframe
        if {"Mutation", "value", "mavedb_hgvs_pro"} <= set(element.value.columns)
    )
    assert not measured.empty

    button = next(button for button in app.button if button.label == "Propose next experiments")
    button.click().run(timeout=60)

    assert not app.exception, [exception.value for exception in app.exception]
    saved_rounds = app.session_state[f"lab_loop_mavedb_session_{accession}"]["rounds"]
    assert len(saved_rounds) == 2
    assert saved_rounds[0]["recorded"]
    assert saved_rounds[0]["outcomes"]
