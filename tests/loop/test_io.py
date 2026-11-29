from __future__ import annotations

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from xynapse.loop.columns import MUTATION_KEY_COLUMNS, TIER1_FEATURE_COLUMNS
from xynapse.loop.io import CandidateLoadError, ObservationLoadError, load_candidates, load_observations
from xynapse.loop.schema import CANONICAL_AA

ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _pool_frames(protein_id: str = "PTEST") -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = []
    for position, wt in enumerate(("A", "C"), start=1):
        for mut in CANONICAL_AA:
            if mut != wt:
                keys.append((protein_id, position, wt, mut))
    predictions = pd.DataFrame(keys, columns=MUTATION_KEY_COLUMNS)
    predictions["ddg_pred"] = np.arange(len(predictions), dtype=float) / 10.0
    predictions["p_impact"] = np.linspace(0.01, 0.99, len(predictions))
    features = pd.DataFrame(keys, columns=MUTATION_KEY_COLUMNS)
    for index, column in enumerate(TIER1_FEATURE_COLUMNS):
        if column not in MUTATION_KEY_COLUMNS:
            features[column] = np.arange(len(features), dtype=float) + index
    predictions["esm_llr"] = features["esm_llr"]
    return predictions, features


def _write_pool(directory: Path, *, prediction_change=None, feature_change=None) -> tuple[Path, pd.DataFrame]:
    directory.mkdir(parents=True, exist_ok=True)
    predictions, features = _pool_frames()
    if prediction_change is not None:
        prediction_change(predictions)
    if feature_change is not None:
        feature_change(features)
    prediction_path = directory / "predictions.parquet"
    feature_path = directory / "features_tier1.parquet"
    predictions.to_parquet(prediction_path, index=False)
    features.to_parquet(feature_path, index=False)
    manifest_path = ROOT / "reports" / "model_artifact_bundle.json"
    provenance = {
        "predictions_sha256": _sha256(prediction_path),
        "features_sha256": _sha256(feature_path),
        "model_artifact_manifest_sha256": _sha256(manifest_path),
    }
    (directory / "pipeline_summary.json").write_text(json.dumps(provenance), encoding="utf-8")
    return directory, features


def test_load_candidates_joins_and_sorts_complete_pipeline_pool(tmp_path: Path) -> None:
    directory, features = _write_pool(tmp_path / "pool")
    pool = load_candidates(directory, "PTEST", "stability")
    assert len(pool) == 38
    assert pool["position"].tolist() == sorted(pool["position"].tolist())
    assert set(TIER1_FEATURE_COLUMNS).issubset(pool.columns)
    assert pool.iloc[0]["wt"] == "A"
    assert pool.iloc[-1]["position"] == 2
    assert len(features) == len(pool)


def test_load_candidates_accepts_either_adjacent_parquet_path(tmp_path: Path) -> None:
    directory, _ = _write_pool(tmp_path / "pool")
    assert len(load_candidates(directory / "predictions.parquet", "PTEST", "function")) == 38
    assert len(load_candidates(directory / "features_tier1.parquet", "PTEST", "stability")) == 38


def test_candidate_loader_fails_on_missing_files_columns_and_target(tmp_path: Path) -> None:
    with pytest.raises(CandidateLoadError, match="predictions.parquet.*does not exist"):
        load_candidates(tmp_path / "missing", "PTEST", "stability")

    directory, _ = _write_pool(tmp_path / "pool")
    with pytest.raises(CandidateLoadError, match="target must be one of"):
        load_candidates(directory, "PTEST", "other")

    (directory / "features_tier1.parquet").unlink()
    pd.DataFrame({"protein_id": ["PTEST"]}).to_parquet(directory / "features_tier1.parquet")
    with pytest.raises(CandidateLoadError, match="features_tier1.parquet.*missing required columns"):
        load_candidates(directory, "PTEST", "stability")


def test_candidate_loader_rejects_duplicate_incomplete_wt_mismatch_and_gap(tmp_path: Path) -> None:
    def duplicate(frame: pd.DataFrame) -> None:
        frame.loc[len(frame)] = frame.iloc[0]

    directory, _ = _write_pool(tmp_path / "duplicate", feature_change=duplicate)
    with pytest.raises(CandidateLoadError, match="duplicate mutation key"):
        load_candidates(directory, "PTEST", "stability")

    def remove_row(frame: pd.DataFrame) -> None:
        frame.drop(index=0, inplace=True)

    directory, _ = _write_pool(tmp_path / "incomplete", feature_change=remove_row)
    with pytest.raises(CandidateLoadError, match="complete mutation table requires"):
        load_candidates(directory, "PTEST", "stability")

    def inconsistent_wt(frame: pd.DataFrame) -> None:
        frame.loc[0, "wt"] = "D"

    directory, _ = _write_pool(tmp_path / "bad_wt", feature_change=inconsistent_wt)
    with pytest.raises(CandidateLoadError, match="wild type is not constant"):
        load_candidates(directory, "PTEST", "stability")

    def remove_first_position(frame: pd.DataFrame) -> None:
        frame.drop(index=frame.index[frame["position"] == 1], inplace=True)

    directory, _ = _write_pool(tmp_path / "gap", feature_change=remove_first_position)
    with pytest.raises(CandidateLoadError, match="positions must be contiguous from 1"):
        load_candidates(directory, "PTEST", "stability")


def test_candidate_loader_requires_matching_keys_and_finite_anchor(tmp_path: Path) -> None:
    def alter_key(frame: pd.DataFrame) -> None:
        at_first_position = frame["position"].eq(1)
        frame.loc[at_first_position, "wt"] = "C"
        frame.loc[at_first_position, "mut"] = [aa for aa in CANONICAL_AA if aa != "C"]

    directory, _ = _write_pool(tmp_path / "key_mismatch", feature_change=alter_key)
    with pytest.raises(CandidateLoadError, match="mutation keys differ"):
        load_candidates(directory, "PTEST", "stability")

    def nonfinite_anchor(frame: pd.DataFrame) -> None:
        frame.loc[0, "ddg_pred"] = np.inf

    directory, _ = _write_pool(tmp_path / "bad_anchor", prediction_change=nonfinite_anchor)
    with pytest.raises(CandidateLoadError, match="ddg_pred.*must be finite"):
        load_candidates(directory, "PTEST", "stability")

    def out_of_range_probability(frame: pd.DataFrame) -> None:
        frame.loc[0, "p_impact"] = 1.1

    directory, _ = _write_pool(tmp_path / "bad_probability", prediction_change=out_of_range_probability)
    with pytest.raises(CandidateLoadError, match="p_impact.*within \\[0, 1\\]"):
        load_candidates(directory, "PTEST", "function")

    def duplicate_feature_mismatch(frame: pd.DataFrame) -> None:
        frame.loc[0, "esm_llr"] += 1.0

    directory, _ = _write_pool(tmp_path / "duplicate_feature_mismatch", prediction_change=duplicate_feature_mismatch)
    with pytest.raises(CandidateLoadError, match="duplicate feature column 'esm_llr' differs"):
        load_candidates(directory, "PTEST", "stability")


def test_candidate_loader_allows_feature_nan_for_later_pool_imputation(tmp_path: Path) -> None:
    def nan_feature(frame: pd.DataFrame) -> None:
        frame.loc[0, "esm_llr"] = np.nan

    def nan_prediction_copy(frame: pd.DataFrame) -> None:
        frame.loc[0, "esm_llr"] = np.nan

    directory, _ = _write_pool(
        tmp_path / "nan_feature", prediction_change=nan_prediction_copy, feature_change=nan_feature
    )
    pool = load_candidates(directory, "PTEST", "stability")
    assert pd.isna(pool.loc[0, "esm_llr"])


def test_observations_average_replicates_and_report_duplicate_warning(tmp_path: Path) -> None:
    directory, _ = _write_pool(tmp_path / "pool")
    candidates = load_candidates(directory, "PTEST", "stability")
    candidate = candidates.iloc[0]
    observations = pd.DataFrame([
        {"protein_id": candidate.protein_id, "position": candidate.position, "wt": candidate.wt,
         "mut": candidate.mut, "value": 1.0},
        {"protein_id": candidate.protein_id, "position": candidate.position, "wt": candidate.wt,
         "mut": candidate.mut, "value": 3.0},
    ])
    valid, report = load_observations(observations, candidates)
    assert len(valid) == 1
    assert valid.loc[0, "value"] == 2.0
    assert valid.loc[0, "replicate_count"] == 2
    assert report.loc[0, "severity"] == "warning"
    assert report.loc[0, "reason"] == "duplicate_key_averaged"
    assert report.loc[0, "row_number"] == 2


def test_optional_assay_id_is_preserved_and_blank_ids_are_supported(tmp_path: Path) -> None:
    directory, _ = _write_pool(tmp_path / "pool")
    candidates = load_candidates(directory, "PTEST", "stability")
    candidate = candidates.iloc[0]
    observations = pd.DataFrame([
        {"protein_id": candidate.protein_id, "position": candidate.position, "wt": candidate.wt,
         "mut": candidate.mut, "value": 1e308, "assay_id": None},
        {"protein_id": candidate.protein_id, "position": candidate.position, "wt": candidate.wt,
         "mut": candidate.mut, "value": 1e308, "assay_id": None},
    ])
    valid, report = load_observations(observations, candidates)
    assert valid.loc[0, "replicate_count"] == 2
    assert pd.isna(valid.loc[0, "assay_id"])
    assert report.loc[0, "severity"] == "warning"


def test_observations_do_not_average_across_distinct_assay_ids(tmp_path: Path) -> None:
    directory, _ = _write_pool(tmp_path / "pool")
    candidates = load_candidates(directory, "PTEST", "stability")
    candidate = candidates.iloc[0]
    observations = pd.DataFrame([
        {"protein_id": candidate.protein_id, "position": candidate.position, "wt": candidate.wt,
         "mut": candidate.mut, "value": 1.0, "assay_id": "assay-a"},
        {"protein_id": candidate.protein_id, "position": candidate.position, "wt": candidate.wt,
         "mut": candidate.mut, "value": 3.0, "assay_id": "assay-b"},
    ])
    valid, report = load_observations(observations, candidates)
    assert valid["value"].tolist() == [1.0, 3.0]
    assert valid["replicate_count"].tolist() == [1, 1]
    assert valid["assay_id"].tolist() == ["assay-a", "assay-b"]
    assert report.empty


def test_observations_report_wt_mismatch_missing_key_and_nonfinite_values(tmp_path: Path) -> None:
    directory, _ = _write_pool(tmp_path / "pool")
    candidates = load_candidates(directory, "PTEST", "stability")
    observations = pd.DataFrame([
        {"protein_id": "PTEST", "position": 1, "wt": "C", "mut": "G", "value": 1.0},
        {"protein_id": "PTEST", "position": 3, "wt": "A", "mut": "C", "value": 2.0},
        {"protein_id": "PTEST", "position": 1, "wt": "A", "mut": "G", "value": np.nan},
        {"protein_id": "PTEST", "position": 1, "wt": "A", "mut": "G", "value": np.inf},
    ])
    valid, report = load_observations(observations, candidates)
    assert valid.empty
    assert report["reason"].tolist() == [
        "wild_type_mismatch", "mutation_not_in_candidate_pool", "value_not_finite_numeric", "value_not_finite_numeric"
    ]


def test_observations_validate_single_substitutions_positions_and_residues(tmp_path: Path) -> None:
    directory, _ = _write_pool(tmp_path / "pool")
    candidates = load_candidates(directory, "PTEST", "stability")
    observations = pd.DataFrame([
        {"protein_id": "PTEST", "position": 0, "wt": "A", "mut": "C", "value": 1.0},
        {"protein_id": "PTEST", "position": 1, "wt": "A", "mut": "A", "value": 1.0},
        {"protein_id": "PTEST", "position": 1, "wt": "B", "mut": "C", "value": 1.0},
    ])
    valid, report = load_observations(observations, candidates)
    assert valid.empty
    assert report["reason"].tolist() == ["position must be a positive 1-based integer", "not_a_substitution", "invalid_wild_type"]


def test_csv_whitespace_unicode_empty_wrong_delimiter_and_large_value(tmp_path: Path) -> None:
    directory, _ = _write_pool(tmp_path / "pool")
    candidates = load_candidates(directory, "PTEST", "stability")
    csv_path = tmp_path / "unicode.csv"
    csv_path.write_text(
        " protein_id, position , wt , mut , value \nPTEST,\u20031\u2003,\u2003A\u2003,\u2003C\u2003,\u20031e308\u2003\nPTEST,1,A,C,1e308\n",
        encoding="utf-8",
    )
    valid, report = load_observations(csv_path, candidates)
    assert valid.loc[0, "value"] == 1e308
    assert valid.loc[0, "replicate_count"] == 2
    assert report.loc[0, "row_number"] == 3

    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ObservationLoadError, match="empty.csv.*empty and has no header"):
        load_observations(empty, candidates)

    header_only = tmp_path / "header.csv"
    header_only.write_text("protein_id,position,wt,mut,value\n", encoding="utf-8")
    empty_valid, empty_report = load_observations(header_only, candidates)
    assert empty_valid.empty and empty_report.empty

    wrong_delimiter = tmp_path / "wrong_delimiter.csv"
    wrong_delimiter.write_text("protein_id;position;wt;mut;value\nPTEST;1;A;C;1\n", encoding="utf-8")
    with pytest.raises(ObservationLoadError, match="wrong_delimiter.csv.*missing required columns"):
        load_observations(wrong_delimiter, candidates)


def test_observation_loader_rejects_candidate_keys_missing_columns_and_absent_files(tmp_path: Path) -> None:
    with pytest.raises(ObservationLoadError, match="missing required columns"):
        load_observations(pd.DataFrame({"protein_id": []}), pd.DataFrame(columns=MUTATION_KEY_COLUMNS))

    with pytest.raises(ObservationLoadError, match="candidate pool: no mutation keys"):
        load_observations(pd.DataFrame(columns=("protein_id", "position", "wt", "mut", "value")),
                          pd.DataFrame(columns=MUTATION_KEY_COLUMNS))

    with pytest.raises(ObservationLoadError, match="missing.csv.*does not exist"):
        load_observations(tmp_path / "missing.csv", pd.DataFrame(columns=MUTATION_KEY_COLUMNS))
