from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from xynapse.combinatorial import design_non_clashing_combo, extract_ca_coordinates


def _predictions() -> pd.DataFrame:
    return pd.DataFrame([
        {"position": 1, "wt": "A", "mut": "V", "ddg_pred": -3.0, "p_impact": 0.1, "rank_class": "low"},
        {"position": 2, "wt": "G", "mut": "A", "ddg_pred": -2.0, "p_impact": 0.2, "rank_class": "low"},
        {"position": 3, "wt": "L", "mut": "I", "ddg_pred": -1.0, "p_impact": 0.3, "rank_class": "low"},
    ])


def test_greedy_selector_skips_close_residue_and_selects_next_candidate():
    coords = {
        1: np.array([0.0, 0.0, 0.0]),
        2: np.array([7.9, 0.0, 0.0]),
        3: np.array([8.0, 0.0, 0.0]),
    }

    selected, _ = design_non_clashing_combo(_predictions(), coords, k_muts=2)

    assert selected["position"].tolist() == [1, 3]
    assert selected["variant"].tolist() == ["A1V", "L3I"]
    assert selected["min_neighbor_dist_angstrom"].tolist() == pytest.approx([8.0, 8.0])


def test_summary_metrics_match_selected_additive_and_independent_scores():
    coords = {
        1: np.array([0.0, 0.0, 0.0]),
        2: np.array([9.0, 0.0, 0.0]),
        3: np.array([0.0, 10.0, 0.0]),
    }

    selected, summary = design_non_clashing_combo(_predictions(), coords, k_muts=3)

    assert summary["additive_ddg_kcal_mol"] == pytest.approx(-6.0)
    assert summary["joint_low_impact_prob"] == pytest.approx((1 - 0.1) * (1 - 0.2) * (1 - 0.3))
    assert summary["min_pairwise_distance_angstrom"] == pytest.approx(9.0)
    assert selected["min_neighbor_dist_angstrom"].tolist() == pytest.approx([9.0, 9.0, 10.0])


def test_empty_candidates_and_missing_coordinates_return_empty_results(tmp_path: Path):
    empty_frame = _predictions().iloc[0:0]
    selected, summary = design_non_clashing_combo(empty_frame, {1: np.zeros(3)})
    assert selected.empty
    assert summary["additive_ddg_kcal_mol"] == 0.0
    assert summary["joint_low_impact_prob"] == 1.0
    assert summary["min_pairwise_distance_angstrom"] == 0.0

    selected, _ = design_non_clashing_combo(_predictions(), {})
    assert selected.empty
    assert extract_ca_coordinates(tmp_path / "missing.pdb") == {}


def test_extract_ca_coordinates_reads_standard_residues_from_first_model(tmp_path: Path):
    pdb_path = tmp_path / "protein.pdb"
    pdb_path.write_text(
        "HEADER    TEST STRUCTURE\n"
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 20.00           C\n"
        "ATOM      2  CA  GLY A   2       4.000   5.000   6.000  1.00 20.00           C\n"
        "END\n",
        encoding="utf-8",
    )

    coordinates = extract_ca_coordinates(pdb_path)
    coordinates_from_text = extract_ca_coordinates(pdb_path.read_text(encoding="utf-8"))

    assert coordinates.keys() == {1, 2}
    assert coordinates[1] == pytest.approx([1.0, 2.0, 3.0])
    assert coordinates[2] == pytest.approx([4.0, 5.0, 6.0])
    assert coordinates_from_text.keys() == {1, 2}
    assert coordinates_from_text[1] == pytest.approx([1.0, 2.0, 3.0])
