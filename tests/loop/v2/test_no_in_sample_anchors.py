from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from xynapse.schema import AA
from scripts.loop_v2_inventory import (
    ROOT,
    InventoryError,
    _oof_candidate,
    _pool_sequence,
    _validate_assay_sources,
    assert_disjoint_members,
    track_l_feature_groups,
)


def _complete_pool(protein_id: str, sequence: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "protein_id": protein_id,
                "position": position,
                "wt": wt,
                "mut": mutant,
            }
            for position, wt in enumerate(sequence, start=1)
            for mutant in AA
            if mutant != wt
        ]
    )


def test_track_l_excludes_frozen_outputs_from_anchor_and_residual_groups() -> None:
    groups = track_l_feature_groups(
        ["esm_llr", "blosum62", "rel_position", "ddg_pred", "p_impact"]
    )
    assert groups == {"anchors": ["esm_llr"], "residual": ["blosum62", "rel_position"]}
    assert "esm_llr" not in groups["residual"]
    assert_disjoint_members(set(groups["anchors"] + groups["residual"]), {"ddg_pred", "p_impact"}, label="fixture")


def test_track_l_requires_esm_anchor_and_rejects_unverified_oof_claims() -> None:
    with pytest.raises(InventoryError, match="requires esm_llr"):
        track_l_feature_groups(["blosum62"])
    with pytest.raises(InventoryError, match="cannot be declared OOF"):
        track_l_feature_groups(["esm_llr", "ddg_pred"], verified_oof_features=("ddg_pred",))


def test_training_pool_wt_consensus_reconstructs_complete_1_based_sequence() -> None:
    pool = _complete_pool("fixture", "AC")
    positions, summary = _pool_sequence(pool, "fixture")
    assert positions == {1: "A", 2: "C"}
    assert summary["scored_positions"] == 2
    assert summary["positions_contiguous_from_one"] is True
    assert summary["pool_has_19_substitutions_per_position"] is True
    assert summary["reconstructed_sequence_sha256"]


def test_training_pool_rejects_conflicting_wild_type_letters() -> None:
    pool = _complete_pool("fixture", "AC")
    pool.loc[0, "wt"] = "C"
    with pytest.raises(InventoryError, match="conflicting pool WT letters"):
        _pool_sequence(pool, "fixture")


def test_meta_training_members_must_exclude_evaluation_members() -> None:
    assert_disjoint_members({"train-a"}, {"heldout-a"}, label="meta fit")
    with pytest.raises(InventoryError, match="overlaps excluded"):
        assert_disjoint_members({"train-a", "heldout-a"}, {"heldout-a"}, label="meta fit")


def test_real_training_inventory_excludes_in_sample_frozen_anchors() -> None:
    inventory_path = ROOT / "docs/loop/v2/DATA_INVENTORY_V2.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    feature_table = inventory["feature_table"]
    groups = feature_table["track_l_feature_groups"]
    frozen_outputs = {"ddg_pred", "p_impact", "logit_p_impact"}
    assert inventory["data_origin"] == "REAL"
    assert groups["anchors"] == ["esm_llr"]
    assert "esm_llr" not in groups["residual"]
    assert frozen_outputs.isdisjoint(feature_table["columns"])
    assert frozen_outputs.isdisjoint(groups["anchors"] + groups["residual"])
    assert feature_table["frozen_output_columns_in_table"] == []
    assert inventory["frozen_model_membership"]["training_prediction_overlap"] == []
    train_proteins = {assay["protein_id"] for assay in inventory["assays"]}
    excluded_proteins = set(
        inventory["frozen_model_membership"]["excluded_test_and_case_study_proteins"]
    )
    assert train_proteins.isdisjoint(excluded_proteins)
    assert all(assay["n_wt_mismatches"] == 0 for assay in inventory["assays"])
    assert all(assay["n_unmatched_label_rows"] == 0 for assay in inventory["assays"])


def test_function_assay_source_is_read_from_source_and_consistent() -> None:
    labels = pd.DataFrame(
        {"assay_id": ["assay-a", "assay-a"], "source": ["dataset-x", "dataset-x"]}
    )
    _validate_assay_sources(labels, Path("labels_function.parquet"), "assay_id")
    labels.loc[1, "source"] = "dataset-y"
    with pytest.raises(InventoryError, match="exactly one source"):
        _validate_assay_sources(labels, Path("labels_function.parquet"), "assay_id")


@pytest.mark.parametrize("prediction_column", ["ddg_pred", "p_impact"])
def test_oof_search_recognizes_frozen_prediction_columns(
    tmp_path: Path, prediction_column: str
) -> None:
    path = tmp_path / "candidate.csv"
    newline = chr(10)
    path.write_text(
        f"protein_id,position,wt,mut,{prediction_column},cv_fold{newline}P1,1,A,C,0.1,0{newline}",
        encoding="utf-8",
    )
    candidate = _oof_candidate(path, tmp_path)
    assert candidate["prediction_columns"] == [prediction_column]
    assert candidate["eligible_row_level_oof_shape"] is True
