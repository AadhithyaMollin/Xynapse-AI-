"""Strict Parquet/CSV IO for candidate pools and assay observations."""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .columns import (
    ANCHOR_COLUMN_BY_TARGET,
    FEATURE_REQUIRED_COLUMNS,
    MUTATION_KEY_COLUMNS,
    NUMERIC_FEATURE_COLUMNS,
    OBSERVATION_REQUIRED_COLUMNS,
    PREDICTION_REQUIRED_COLUMNS,
    TARGETS,
)
from .schema import CANONICAL_AA, LoopInputError, MutationKey


class CandidateLoadError(LoopInputError):
    """Candidate parquet files cannot satisfy the declared pipeline schema."""


class ObservationLoadError(LoopInputError):
    """An observation file cannot be read or does not declare required columns."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise CandidateLoadError(f"{path}: could not hash provenance input: {exc}") from exc
    return digest.hexdigest()


def _read_provenance_record(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CandidateLoadError(f"{path}: could not read valid provenance JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise CandidateLoadError(f"{path}: provenance must be a JSON object")
    return payload


def _validate_provenance(
    prediction_path: Path,
    feature_path: Path,
    provenance_path: Path | None,
) -> None:
    project_root = Path(__file__).resolve().parents[3]
    if provenance_path is None:
        adjacent_summary = prediction_path.parent / "pipeline_summary.json"
        provenance_path = adjacent_summary if adjacent_summary.is_file() else project_root / "docs/loop/DATA_INVENTORY.json"
    if not provenance_path.is_file():
        raise CandidateLoadError(
            f"{provenance_path}: missing provenance record; provide pipeline_summary.json with predictions_sha256, "
            "features_sha256, and model_artifact_manifest_sha256"
        )
    payload = _read_provenance_record(provenance_path)
    if "processed_files" in payload:
        files = payload.get("processed_files")
        if not isinstance(files, dict):
            raise CandidateLoadError(f"{provenance_path}: provenance field 'processed_files' must be an object")
        prediction_entry = files.get("predictions.parquet")
        feature_entry = files.get("features_tier1.parquet")
        model_entry = payload.get("model_bundle")
        if not isinstance(prediction_entry, dict):
            raise CandidateLoadError(f"{provenance_path}: missing provenance field 'processed_files.predictions.parquet'")
        if not isinstance(feature_entry, dict):
            raise CandidateLoadError(f"{provenance_path}: missing provenance field 'processed_files.features_tier1.parquet'")
        if not isinstance(model_entry, dict):
            raise CandidateLoadError(f"{provenance_path}: missing provenance field 'model_bundle'")
        expected_prediction_hash = prediction_entry.get("sha256")
        expected_feature_hash = feature_entry.get("sha256")
        expected_manifest_hash = model_entry.get("manifest_sha256")
    else:
        expected_prediction_hash = payload.get("predictions_sha256")
        expected_feature_hash = payload.get("features_sha256")
        expected_manifest_hash = payload.get("model_artifact_manifest_sha256")
    for field, value in (
        ("predictions_sha256", expected_prediction_hash),
        ("features_sha256", expected_feature_hash),
        ("model_artifact_manifest_sha256", expected_manifest_hash),
    ):
        if not isinstance(value, str) or not value:
            raise CandidateLoadError(f"{provenance_path}: missing provenance field '{field}'")
    observed_prediction_hash = _sha256(prediction_path)
    if observed_prediction_hash != expected_prediction_hash:
        raise CandidateLoadError(
            f"{prediction_path}: provenance predictions_sha256 mismatch; expected {expected_prediction_hash}, "
            f"observed {observed_prediction_hash} from {provenance_path}"
        )
    observed_feature_hash = _sha256(feature_path)
    if observed_feature_hash != expected_feature_hash:
        raise CandidateLoadError(
            f"{feature_path}: provenance features_sha256 mismatch; expected {expected_feature_hash}, "
            f"observed {observed_feature_hash} from {provenance_path}"
        )
    manifest_path = project_root / "reports/model_artifact_bundle.json"
    if not manifest_path.is_file():
        raise CandidateLoadError(f"{manifest_path}: frozen model-artifact manifest required by provenance is missing")
    observed_manifest_hash = _sha256(manifest_path)
    if observed_manifest_hash != expected_manifest_hash:
        raise CandidateLoadError(
            f"{manifest_path}: provenance model_artifact_manifest_sha256 mismatch; expected "
            f"{expected_manifest_hash}, observed {observed_manifest_hash} from {provenance_path}"
        )


ERROR_REPORT_COLUMNS = (
    "row_number",
    "protein_id",
    "position",
    "wt",
    "mut",
    "reason",
    "severity",
    "expected",
    "observed",
)


def _missing_columns(frame: pd.DataFrame, required: tuple[str, ...], path: Path) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise CandidateLoadError(f"{path}: missing required columns {missing}; expected {list(required)}")


def _protein_rows(frame: pd.DataFrame, protein_id: str, path: Path) -> pd.DataFrame:
    if "protein_id" not in frame.columns:
        raise CandidateLoadError(f"{path}: missing required column 'protein_id'")
    ids = frame["protein_id"].astype("string").str.strip()
    result = frame.loc[ids == protein_id].copy()
    if result.empty:
        raise CandidateLoadError(f"{path}: no rows found for protein_id={protein_id!r}")
    return result


def _validate_positions(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    converted: list[int] = []
    for index, value in frame["position"].items():
        if isinstance(value, (bool, np.bool_)):
            raise CandidateLoadError(f"{path}: row {index!r}, column 'position' must be a positive integer, got {value!r}")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise CandidateLoadError(f"{path}: row {index!r}, column 'position' is not numeric: {value!r}") from exc
        if not math.isfinite(number) or not number.is_integer() or number < 1:
            raise CandidateLoadError(f"{path}: row {index!r}, column 'position' must be a positive integer, got {value!r}")
        converted.append(int(number))
    result = frame.copy()
    result["position"] = np.asarray(converted, dtype=np.int64)
    return result


def _validate_key_rows(frame: pd.DataFrame, path: Path, *, complete: bool) -> pd.DataFrame:
    result = _validate_positions(frame, path)
    for column in ("protein_id", "wt", "mut"):
        if result[column].isna().any():
            index = result.index[result[column].isna()][0]
            raise CandidateLoadError(f"{path}: row {index!r}, column {column!r} is missing")
        result[column] = result[column].astype(str)
    for index, row in result.iterrows():
        if not row["protein_id"].strip():
            raise CandidateLoadError(f"{path}: row {index!r}, column 'protein_id' is empty")
        for column in ("wt", "mut"):
            value = row[column]
            if len(value) != 1 or value not in CANONICAL_AA:
                raise CandidateLoadError(
                    f"{path}: row {index!r}, column {column!r} must be a canonical one-letter residue, got {value!r}"
                )
        if row["wt"] == row["mut"]:
            raise CandidateLoadError(f"{path}: row {index!r} is not a substitution because wt == mut == {row['wt']!r}")
    duplicated = result.duplicated(list(MUTATION_KEY_COLUMNS), keep=False)
    if duplicated.any():
        example = result.loc[duplicated, list(MUTATION_KEY_COLUMNS)].iloc[0].to_dict()
        raise CandidateLoadError(f"{path}: duplicate mutation key {example}")

    wt_counts = result.groupby("position", sort=True)["wt"].nunique()
    if not wt_counts.eq(1).all():
        position = int(wt_counts.index[wt_counts.ne(1)][0])
        raise CandidateLoadError(f"{path}: wild type is not constant at position {position}")
    positions = sorted(int(value) for value in result["position"].unique())
    if not positions:
        raise CandidateLoadError(f"{path}: no mutation positions found")
    expected_positions = list(range(1, positions[-1] + 1))
    if positions != expected_positions:
        missing = sorted(set(expected_positions) - set(positions))
        raise CandidateLoadError(f"{path}: positions must be contiguous from 1; missing positions {missing}")

    if complete:
        counts = result.groupby("position", sort=True)["mut"].agg("nunique")
        incomplete = counts[counts != len(CANONICAL_AA) - 1]
        if not incomplete.empty:
            position = int(incomplete.index[0])
            raise CandidateLoadError(
                f"{path}: complete mutation table requires {len(CANONICAL_AA) - 1} unique substitutions "
                f"at position {position}, found {int(incomplete.iloc[0])}"
            )
        expected_rows = (len(CANONICAL_AA) - 1) * len(positions)
        if len(result) != expected_rows:
            raise CandidateLoadError(f"{path}: complete table expected {expected_rows} rows, found {len(result)}")
    return result


def _numeric_column(frame: pd.DataFrame, column: str, path: Path, *, allow_nan: bool) -> pd.DataFrame:
    try:
        converted = pd.to_numeric(frame[column], errors="raise").astype(float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CandidateLoadError(f"{path}: column {column!r} must be numeric: {exc}") from exc
    values = converted.to_numpy(dtype=float)
    bad = np.isinf(values) | (np.isnan(values) & (not allow_nan))
    if bad.any():
        index = frame.index[int(np.flatnonzero(bad)[0])]
        expectation = "finite or NaN" if allow_nan else "finite"
        raise CandidateLoadError(f"{path}: row {index!r}, column {column!r} must be {expectation}, got {frame.at[index, column]!r}")
    result = frame.copy()
    result[column] = converted
    return result


def _resolve_paths(path: str | Path) -> tuple[Path, Path]:
    source = Path(path)
    if source.is_dir() or source.suffix.lower() != ".parquet":
        return source / "predictions.parquet", source / "features_tier1.parquet"
    if source.name == "features_tier1.parquet":
        return source.parent / "predictions.parquet", source
    return source, source.parent / "features_tier1.parquet"


def load_candidates(
    path: str | Path,
    protein_id: str,
    target: str,
    *,
    provenance_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load one complete, provenance-verified frozen-model pool.

    ``path`` may be the output directory or either adjacent Parquet file. A
    pipeline summary must bind both table hashes and the frozen model-artifact
    manifest; when absent, the verified repository inventory is checked.
    """
    if not isinstance(protein_id, str) or not protein_id.strip():
        raise CandidateLoadError("protein_id must be a non-empty string")
    protein_id = protein_id.strip()
    if not isinstance(target, str) or target not in TARGETS:
        raise CandidateLoadError(f"target must be one of {sorted(TARGETS)}, got {target!r}")
    prediction_path, feature_path = _resolve_paths(path)
    for table_path in (prediction_path, feature_path):
        if not table_path.is_file():
            raise CandidateLoadError(f"{table_path}: required candidate parquet file does not exist")
    try:
        predictions = pd.read_parquet(prediction_path)
    except Exception as exc:
        raise CandidateLoadError(f"{prediction_path}: could not read candidate predictions parquet: {exc}") from exc
    try:
        features = pd.read_parquet(feature_path)
    except Exception as exc:
        raise CandidateLoadError(f"{feature_path}: could not read Tier-1 features parquet: {exc}") from exc

    _missing_columns(predictions, PREDICTION_REQUIRED_COLUMNS, prediction_path)
    _missing_columns(features, FEATURE_REQUIRED_COLUMNS, feature_path)
    _validate_provenance(
        prediction_path,
        feature_path,
        Path(provenance_path) if provenance_path is not None else None,
    )
    predictions = _protein_rows(predictions, protein_id, prediction_path)
    features = _protein_rows(features, protein_id, feature_path)
    predictions = _validate_key_rows(predictions, prediction_path, complete=True)
    features = _validate_key_rows(features, feature_path, complete=True)
    for column in NUMERIC_FEATURE_COLUMNS:
        features = _numeric_column(features, column, feature_path, allow_nan=True)

    key_columns = list(MUTATION_KEY_COLUMNS)
    prediction_keys = set(predictions[key_columns].itertuples(index=False, name=None))
    feature_keys = set(features[key_columns].itertuples(index=False, name=None))
    if prediction_keys != feature_keys:
        prediction_only = sorted(prediction_keys - feature_keys)[:3]
        feature_only = sorted(feature_keys - prediction_keys)[:3]
        raise CandidateLoadError(
            f"{prediction_path} and {feature_path}: mutation keys differ between predictions and features; "
            f"prediction_only={prediction_only}, feature_only={feature_only}"
        )

    duplicate_features = [
        column for column in NUMERIC_FEATURE_COLUMNS if column in predictions.columns
    ]
    for column in duplicate_features:
        predictions = _numeric_column(predictions, column, prediction_path, allow_nan=True)
        comparison = predictions[key_columns + [column]].merge(
            features[key_columns + [column]], on=key_columns, how="inner", validate="one_to_one",
            suffixes=("_prediction", "_feature"),
        )
        left = comparison[f"{column}_prediction"].to_numpy(dtype=float)
        right = comparison[f"{column}_feature"].to_numpy(dtype=float)
        equal = np.isclose(left, right, rtol=1e-12, atol=1e-12, equal_nan=True)
        if not equal.all():
            index = int(np.flatnonzero(~equal)[0])
            key = comparison.loc[index, key_columns].to_dict()
            raise CandidateLoadError(
                f"{prediction_path} and {feature_path}: duplicate feature column {column!r} differs at key {key}"
            )

    predictions = predictions.loc[:, list(dict.fromkeys(PREDICTION_REQUIRED_COLUMNS))]
    features = features.loc[:, list(dict.fromkeys(FEATURE_REQUIRED_COLUMNS))]
    anchor = ANCHOR_COLUMN_BY_TARGET[target]
    predictions = _numeric_column(predictions, anchor, prediction_path, allow_nan=False)
    if target == "function":
        invalid_probability = ~predictions[anchor].between(0.0, 1.0, inclusive="both")
        if invalid_probability.any():
            index = predictions.index[invalid_probability][0]
            raise CandidateLoadError(f"{prediction_path}: row {index!r}, column 'p_impact' must be within [0, 1]")
    try:
        joined = predictions.merge(
            features, on=list(MUTATION_KEY_COLUMNS), how="outer", validate="one_to_one", indicator=True
        )
    except pd.errors.MergeError as exc:
        raise CandidateLoadError(f"prediction/features join is not one-to-one: {exc}") from exc
    unmatched = joined["_merge"] != "both"
    if unmatched.any():
        examples = joined.loc[unmatched, list(MUTATION_KEY_COLUMNS) + ["_merge"]].head(3).to_dict("records")
        raise CandidateLoadError(
            f"{prediction_path} and {feature_path}: mutation keys differ between predictions and features; examples={examples}"
        )
    joined = joined.drop(columns="_merge")
    joined = joined.sort_values(list(MUTATION_KEY_COLUMNS), kind="mergesort").reset_index(drop=True)
    return joined


def _read_observations(source: str | Path | pd.DataFrame) -> tuple[pd.DataFrame, str, bool]:
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
        source_name = "<dataframe>"
        csv_source = False
    else:
        path = Path(source)
        source_name = str(path)
        if not path.is_file():
            raise ObservationLoadError(f"{path}: observations file does not exist")
        try:
            frame = pd.read_csv(path, encoding="utf-8-sig", skip_blank_lines=False)
        except pd.errors.EmptyDataError as exc:
            raise ObservationLoadError(f"{path}: observations file is empty and has no header") from exc
        except (OSError, UnicodeError, pd.errors.ParserError) as exc:
            raise ObservationLoadError(f"{path}: could not parse observations CSV: {exc}") from exc
        csv_source = True
    frame.columns = [str(column).strip() for column in frame.columns]
    if len(frame.columns) != len(set(frame.columns)):
        raise ObservationLoadError(f"{source_name}: duplicate column names after whitespace normalization")
    missing = [column for column in OBSERVATION_REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ObservationLoadError(
            f"{source_name}: missing required columns {missing}; expected {list(OBSERVATION_REQUIRED_COLUMNS)}"
        )
    return frame, source_name, csv_source


def _string_value(value: Any) -> str | None:
    if pd.isna(value):
        return None
    return str(value).strip()


def _parse_position(value: Any) -> int:
    if isinstance(value, (bool, np.bool_)) or pd.isna(value):
        raise ValueError("position must be a positive 1-based integer")
    if isinstance(value, str):
        value = value.strip()
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("position must be a positive 1-based integer") from exc
    if not math.isfinite(numeric) or not numeric.is_integer() or numeric < 1:
        raise ValueError("position must be a positive 1-based integer")
    return int(numeric)


def _error_row(row_number: int, row: dict[str, Any], reason: str, severity: str = "error", expected: str = "") -> dict[str, Any]:
    return {
        "row_number": row_number,
        "protein_id": row.get("protein_id"),
        "position": row.get("position"),
        "wt": row.get("wt"),
        "mut": row.get("mut"),
        "reason": reason,
        "severity": severity,
        "expected": expected,
        "observed": row.get("value"),
    }


def load_observations(
    source: str | Path | pd.DataFrame,
    candidates: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate rows against a candidate pool and report every rejected row.

    Replicates with the same mutation key and assay id are averaged. Duplicate
    rows after the first produce warning entries; invalid rows are never hidden.
    CSV row numbers are physical line numbers (header is line one); dataframe
    row numbers are one-based data ordinals.
    """
    frame, source_name, csv_source = _read_observations(source)
    candidate_missing = [column for column in MUTATION_KEY_COLUMNS if column not in candidates.columns]
    if candidate_missing:
        raise ObservationLoadError(f"candidate pool: missing key columns {candidate_missing}")
    if candidates.empty:
        raise ObservationLoadError("candidate pool: no mutation keys are available")
    candidate_keys: set[tuple[str, int, str, str]] = set()
    expected_wt: dict[tuple[str, int], str] = {}
    for row_number, row in candidates.iterrows():
        try:
            protein = _string_value(row["protein_id"])
            position = _parse_position(row["position"])
            wt = _string_value(row["wt"])
            mutant = _string_value(row["mut"])
            key_object = MutationKey(protein, position, wt, mutant)
        except (TypeError, ValueError) as exc:
            raise ObservationLoadError(f"candidate pool: row {row_number!r} has an invalid mutation key: {exc}") from exc
        key = (key_object.protein_id or "", key_object.position, key_object.wt, key_object.mut)
        if key in candidate_keys:
            raise ObservationLoadError(f"candidate pool: duplicate mutation key {key}")
        candidate_keys.add(key)
        position_key = (key[0], key[1])
        prior = expected_wt.setdefault(position_key, key[2])
        if prior != key[2]:
            raise ObservationLoadError(f"candidate pool: inconsistent wild type at {position_key}")

    valid_records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    source_rows: dict[tuple[str, int, str, str, str | None], list[int]] = defaultdict(list)
    for ordinal, (_, series) in enumerate(frame.iterrows(), start=1):
        row_number = ordinal + 1 if csv_source else ordinal
        row = series.to_dict()
        protein = _string_value(row.get("protein_id"))
        wt = _string_value(row.get("wt"))
        mutant = _string_value(row.get("mut"))
        assay = _string_value(row.get("assay_id")) if "assay_id" in frame.columns else None
        try:
            position = _parse_position(row.get("position"))
        except ValueError as exc:
            errors.append(_error_row(row_number, row, str(exc), expected="positive integer position"))
            continue
        normalized = {**row, "protein_id": protein, "position": position, "wt": wt, "mut": mutant}
        if protein is None or not protein:
            errors.append(_error_row(row_number, normalized, "missing_protein_id", expected="non-empty protein_id"))
            continue
        if wt is None or len(wt) != 1 or wt not in CANONICAL_AA:
            errors.append(_error_row(row_number, normalized, "invalid_wild_type", expected="canonical one-letter amino acid"))
            continue
        if mutant is None or len(mutant) != 1 or mutant not in CANONICAL_AA:
            errors.append(_error_row(row_number, normalized, "invalid_mutant", expected="canonical one-letter amino acid"))
            continue
        if wt == mutant:
            errors.append(_error_row(row_number, normalized, "not_a_substitution", expected="wt different from mut"))
            continue
        observed_wt = expected_wt.get((protein, position))
        if observed_wt is not None and observed_wt != wt:
            errors.append(_error_row(
                row_number, normalized, "wild_type_mismatch", expected=f"wt={observed_wt} at {protein}:{position}"
            ))
            continue
        key = (protein, position, wt, mutant)
        if key not in candidate_keys:
            errors.append(_error_row(row_number, normalized, "mutation_not_in_candidate_pool", expected="existing candidate mutation key"))
            continue
        try:
            raw_value = row.get("value")
            if isinstance(raw_value, str):
                raw_value = raw_value.strip()
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError):
            value = math.nan
        if not math.isfinite(value):
            errors.append(_error_row(row_number, normalized, "value_not_finite_numeric", expected="finite numeric assay value"))
            continue
        record = {
            "protein_id": protein,
            "position": position,
            "wt": wt,
            "mut": mutant,
            "value": value,
            "replicate_count": 1,
        }
        if "assay_id" in frame.columns:
            record["assay_id"] = assay
        valid_records.append(record)
        group_key = (protein, position, wt, mutant, assay)
        source_rows[group_key].append(row_number)

    group_columns = list(MUTATION_KEY_COLUMNS)
    if "assay_id" in frame.columns:
        group_columns.append("assay_id")
    if valid_records:
        grouped_records: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for record in valid_records:
            group_key = tuple(record[column] for column in group_columns)
            grouped_records[group_key].append(record)
        aggregated: list[dict[str, Any]] = []
        ordered_groups = sorted(
            grouped_records.items(),
            key=lambda item: (
                item[0][0], item[0][1], item[0][2], item[0][3],
                str(item[0][4]) if len(item[0]) > 4 and item[0][4] is not None else "",
            ),
        )
        for group_key, group in ordered_groups:
            group_dict = dict(zip(group_columns, group_key))
            count = len(group)
            mean_value = math.fsum(float(record["value"]) / count for record in group)
            if not math.isfinite(mean_value):
                raise ObservationLoadError(f"{source_name}: replicate mean is non-finite for key {group_dict}")
            aggregated.append({**group_dict, "value": mean_value, "replicate_count": count})
            row_key = (
                group_dict["protein_id"], group_dict["position"], group_dict["wt"], group_dict["mut"],
                group_dict.get("assay_id"),
            )
            rows = source_rows[row_key]
            for duplicate_row in rows[1:]:
                errors.append(_error_row(
                    duplicate_row,
                    group_dict,
                    "duplicate_key_averaged",
                    severity="warning",
                    expected=f"replicates averaged; replicate_count={count}",
                ))
        valid = pd.DataFrame(aggregated)
        valid = valid.sort_values(group_columns, kind="mergesort").reset_index(drop=True)
        output_columns = list(MUTATION_KEY_COLUMNS) + ["value", "replicate_count"]
        if "assay_id" in frame.columns:
            output_columns.append("assay_id")
        valid = valid[output_columns]
    else:
        output_columns = list(MUTATION_KEY_COLUMNS) + ["value", "replicate_count"]
        if "assay_id" in frame.columns:
            output_columns.append("assay_id")
        valid = pd.DataFrame(columns=output_columns)
    error_report = pd.DataFrame(errors, columns=ERROR_REPORT_COLUMNS)
    if not error_report.empty:
        error_report = error_report.sort_values(["row_number", "severity"], kind="mergesort").reset_index(drop=True)
    return valid, error_report
