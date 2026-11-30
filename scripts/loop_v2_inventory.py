#!/usr/bin/env python3
"""Build the leakage-safe v2 training-cohort inventory from verified real tables."""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from xynapse.schema import AA, MUT_KEYS

INVENTORY_PATH = ROOT / "docs/loop/DATA_INVENTORY.json"
MODEL_ROOT = ROOT / "models/esm2_t12_35M"
MODEL_METADATA = {
    "stability": MODEL_ROOT / "stability_tier1.json",
    "function": MODEL_ROOT / "function_tier1.json",
}
FROZEN_OUTPUTS = frozenset({"ddg_pred", "p_impact", "logit_p_impact"})
OOF_MARKERS = ("oof", "out_of_fold", "out-of-fold", "grouped", "fold", "cv")
OOF_PREDICTION_MARKERS = ("oof_pred", "oof_prediction", "prediction", "predicted", "y_pred", "ddg_pred", "p_impact")


class InventoryError(ValueError):
    """The real training-cohort inputs cannot support a leakage-safe inventory."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise InventoryError(f"{path}: cannot hash input: {exc}") from exc
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InventoryError(f"{path}: cannot read JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise InventoryError(f"{path}: expected a JSON object")
    return value


def _resolve_data_root(override: str | None, inventory: dict[str, Any]) -> Path:
    supplied = override or os.environ.get("XYNAPSE_DATA_ROOT") or inventory.get("data_root")
    if not isinstance(supplied, str) or not supplied.strip():
        raise InventoryError("pass --data-root or set XYNAPSE_DATA_ROOT")
    candidate = Path(supplied).expanduser().resolve()
    if candidate.name == "processed" and candidate.is_dir():
        candidate = candidate.parent
    if not candidate.is_dir() or not (candidate / "processed").is_dir():
        raise InventoryError(f"{candidate}: data root must contain processed/")
    return candidate


def _verified_table(root: Path, inventory: dict[str, Any], name: str) -> tuple[Path, str]:
    entry = inventory.get("processed_files", {}).get(name)
    if not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str):
        raise InventoryError(f"DATA_INVENTORY.json has no checksum for processed_files.{name}")
    path = root / "processed" / name
    observed = _sha256(path)
    if observed != entry["sha256"]:
        raise InventoryError(f"{path}: SHA-256 mismatch with DATA_INVENTORY.json")
    return path, observed


def _esm_max_length() -> int:
    source = ROOT / "src/xynapse/esm_scoring.py"
    try:
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    except (OSError, SyntaxError) as exc:
        raise InventoryError(f"{source}: cannot inspect ESM sequence limit: {exc}") from exc
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "MAX_LEN" for target in node.targets
        ):
            if isinstance(node.value, ast.Constant) and type(node.value.value) is int:
                return node.value.value
    raise InventoryError(f"{source}: MAX_LEN is not a literal integer assignment")


def track_l_feature_groups(
    feature_names: list[str], *, verified_oof_features: tuple[str, ...] = ()
) -> dict[str, list[str]]:
    """Separate label-free anchors/residuals and reject in-sample frozen outputs."""
    if "esm_llr" not in feature_names:
        raise InventoryError("Track L requires esm_llr as its canonical anchor")
    if set(verified_oof_features) & FROZEN_OUTPUTS:
        raise InventoryError("frozen-model outputs cannot be declared OOF without verified evidence")
    anchors = ["esm_llr", *[name for name in verified_oof_features if name != "esm_llr"]]
    residual = [name for name in feature_names if name not in anchors and name not in FROZEN_OUTPUTS]
    leaked = sorted(set(anchors + residual) & FROZEN_OUTPUTS)
    if leaked:
        raise InventoryError(f"Track L contains in-sample frozen-model outputs: {leaked}")
    return {"anchors": anchors, "residual": residual}


def assert_disjoint_members(included: set[str], excluded: set[str], *, label: str) -> None:
    overlap = sorted(included & excluded)
    if overlap:
        raise InventoryError(f"{label} overlaps excluded evaluation members: {overlap}")


def _pool_sequence(pool: pd.DataFrame, protein_id: str) -> tuple[dict[int, str], dict[str, Any]]:
    if pool.empty:
        raise InventoryError(f"{protein_id}: no scored Tier-1 rows")
    if pool["position"].isna().any() or not pd.api.types.is_integer_dtype(pool["position"]):
        raise InventoryError(f"{protein_id}: scored positions must be non-null integers")
    by_position: dict[int, str] = {}
    incomplete: list[int] = []
    inconsistent: list[int] = []
    for position, rows in pool.groupby("position", sort=True):
        pos = int(position)
        wt_values = sorted(rows["wt"].astype(str).unique())
        if len(wt_values) != 1:
            inconsistent.append(pos)
            continue
        wt = wt_values[0]
        if wt not in AA:
            raise InventoryError(f"{protein_id} position {pos}: non-canonical WT residue {wt!r}")
        by_position[pos] = wt
        observed = set(rows["mut"].astype(str))
        expected = set(AA) - {wt}
        if observed != expected or len(rows) != len(expected):
            incomplete.append(pos)
    if inconsistent:
        raise InventoryError(f"{protein_id}: conflicting pool WT letters at positions {inconsistent[:20]}")
    positions = sorted(by_position)
    contiguous = positions == list(range(1, positions[-1] + 1))
    sequence = "".join(by_position[pos] for pos in positions) if contiguous else None
    sequence_hash = hashlib.sha256(sequence.encode("ascii")).hexdigest() if sequence is not None else None
    return by_position, {
        "scored_positions": len(by_position),
        "scored_position_min": positions[0],
        "scored_position_max": positions[-1],
        "positions_contiguous_from_one": contiguous,
        "pool_has_19_substitutions_per_position": not incomplete,
        "incomplete_substitution_positions": incomplete,
        "reconstructed_sequence_sha256": sequence_hash,
        "sequence_source": "unique per-position wt consensus from features_tier1.parquet; raw sequence not exported",
    }


def _oof_candidate(path: Path, root: Path) -> dict[str, Any]:
    suffix = path.suffix.casefold()
    rows: int | None = None
    if suffix == ".parquet":
        parquet = pq.ParquetFile(path)
        columns = list(parquet.schema_arrow.names)
        rows = parquet.metadata.num_rows
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            columns = next(csv.reader(stream), [])
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = max(sum(1 for _ in stream) - 1, 0)
    elif suffix == ".json" and path.stat().st_size <= 20_000:
        payload = _read_json(path)
        columns = list(payload)
    else:
        columns = []
    normalized = {re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_") for name in columns}
    has_keys = set(MUT_KEYS).issubset(columns)
    prediction_columns = sorted(
        name for name in columns
        if any(marker in re.sub(r"[^a-z0-9]+", "_", name.casefold()) for marker in OOF_PREDICTION_MARKERS)
    )
    grouping_columns = sorted(set(columns) & {"cluster_id", "cv_fold", "fold", "split_id"})
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": _sha256(path),
        "rows": rows,
        "columns": columns,
        "has_complete_mutation_keys": has_keys,
        "prediction_columns": prediction_columns,
        "grouping_columns": grouping_columns,
        "eligible_row_level_oof_shape": bool(has_keys and prediction_columns and grouping_columns),
    }


def _find_oof_candidates(root: Path) -> list[dict[str, Any]]:
    candidates: set[Path] = set()
    processed = root / "processed"
    for path in processed.iterdir():
        if path.is_file() and (
            any(marker in path.name.casefold() for marker in OOF_MARKERS)
            or path.name in {"train_ddg.parquet", "train_function.parquet"}
        ) and path.suffix.casefold() in {".csv", ".parquet", ".json"}:
            candidates.add(path)
    reports = root / "reports"
    for directory, dirs, names in os.walk(reports):
        current = Path(directory)
        dirs[:] = sorted(
            name for name in dirs
            if name not in {"episodes", "checkpoints", "__pycache__"}
        )
        for name in names:
            path = current / name
            if path.suffix.casefold() not in {".csv", ".parquet", ".json"}:
                continue
            if any(marker in name.casefold() for marker in OOF_MARKERS):
                candidates.add(path)
    return [_oof_candidate(path, root) for path in sorted(candidates)]


def _validate_assay_sources(
    train: pd.DataFrame, label_path: Path, assay_column: str
) -> None:
    sources_per_assay = train.groupby(assay_column)["source"].nunique()
    if (sources_per_assay != 1).any():
        bad = sources_per_assay[sources_per_assay != 1].index.astype(str).tolist()
        raise InventoryError(f"{label_path}: each assay must have exactly one source: {bad[:20]}")


def _target_inventory(
    *, target: str, labels: pd.DataFrame, features: pd.DataFrame,
    label_path: Path, label_sha256: str, value_column: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    required = set(MUT_KEYS) | {"split_id", "cluster_id", value_column, "source"}
    if target == "function":
        required.add("assay_id")
    missing = sorted(required - set(labels.columns))
    if missing:
        raise InventoryError(f"{label_path}: missing columns {missing}")
    if labels[list(required)].isna().any().any():
        raise InventoryError(f"{label_path}: required label/membership columns contain nulls")
    if labels.duplicated(MUT_KEYS).any():
        raise InventoryError(f"{label_path}: duplicate mutation keys")
    if not np.isfinite(labels[value_column].to_numpy(dtype=np.float64)).all():
        raise InventoryError(f"{label_path}: {value_column} contains non-finite labels")
    if (labels["position"].astype(int) < 1).any():
        raise InventoryError(f"{label_path}: mutation positions must be 1-based")

    train = labels.loc[labels["split_id"].astype(str).eq("train")].copy()
    if train.empty:
        raise InventoryError(f"{label_path}: no split_id=train rows")
    clusters_per_protein = train.groupby("protein_id")["cluster_id"].nunique()
    if (clusters_per_protein != 1).any():
        bad = clusters_per_protein[clusters_per_protein != 1].index.astype(str).tolist()
        raise InventoryError(f"{label_path}: proteins map to multiple train clusters: {bad[:20]}")
    _validate_assay_sources(
        train, label_path, "protein_id" if target == "stability" else "assay_id"
    )
    if target == "stability":
        sources_per_protein = train.groupby("protein_id")["source"].nunique()
        if (sources_per_protein != 1).any():
            bad = sources_per_protein[sources_per_protein != 1].index.astype(str).tolist()
            raise InventoryError(f"{label_path}: v1 stability oracle requires one source per protein: {bad[:20]}")
        group_columns = ["protein_id", "cluster_id"]
    else:
        assays_per_protein = train.groupby("protein_id")["assay_id"].nunique()
        if (assays_per_protein != 1).any():
            bad = assays_per_protein[assays_per_protein != 1].index.astype(str).tolist()
            raise InventoryError(f"{label_path}: expected one function assay per protein: {bad[:20]}")
        group_columns = ["protein_id", "cluster_id", "assay_id"]

    protein_features = {
        str(protein_id): group.copy()
        for protein_id, group in features.groupby("protein_id", sort=False)
    }
    records: list[dict[str, Any]] = []
    wt_mismatch_rows: list[dict[str, Any]] = []
    for group_key, assay_labels in train.groupby(group_columns, sort=True, dropna=False):
        values = group_key if isinstance(group_key, tuple) else (group_key,)
        protein_id = str(values[0])
        cluster_id = str(values[1])
        assay_id = str(values[2]) if target == "function" else protein_id
        pool = protein_features.get(protein_id, features.iloc[0:0].copy())
        sequence_by_position, sequence_summary = _pool_sequence(pool, protein_id)
        mismatches = []
        for row in assay_labels.itertuples(index=False):
            pos = int(getattr(row, "position"))
            wt = str(getattr(row, "wt"))
            if sequence_by_position.get(pos) != wt:
                mismatch = {
                    "protein_id": protein_id,
                    "assay_id": assay_id,
                    "position": pos,
                    "label_wt": wt,
                    "pool_wt": sequence_by_position.get(pos),
                    "mut": str(getattr(row, "mut")),
                }
                mismatches.append(mismatch)
                wt_mismatch_rows.append(mismatch)
        if len(mismatches) / len(assay_labels) > 0.01:
            raise InventoryError(
                f"{protein_id}: WT mismatch rate exceeds 1%; quarantine {label_path}. "
                f"First rows: {mismatches[:10]}"
            )

        scored_rows = len(pool)
        joined = assay_labels.merge(
            pool[MUT_KEYS], on=MUT_KEYS, how="inner", validate="one_to_one"
        )
        matched_keys = set(map(tuple, joined[MUT_KEYS].itertuples(index=False, name=None)))
        unmatched = [
            {
                "protein_id": str(row.protein_id),
                "position": int(row.position),
                "wt": str(row.wt),
                "mut": str(row.mut),
            }
            for row in assay_labels.itertuples(index=False)
            if (str(row.protein_id), int(row.position), str(row.wt), str(row.mut)) not in matched_keys
        ]
        if scored_rows == 0:
            raise InventoryError(f"{protein_id}: training assay has no scored feature pool")
        if not sequence_summary["positions_contiguous_from_one"]:
            raise InventoryError(f"{protein_id}: pool positions are not contiguous from position one")
        if not sequence_summary["pool_has_19_substitutions_per_position"]:
            raise InventoryError(f"{protein_id}: Tier-1 pool is incomplete at one or more scored positions")
        record = {
            "target": target,
            "protein_id": protein_id,
            "assay_id": assay_id,
            "cluster_id": cluster_id,
            "label_source": str(assay_labels["source"].iloc[0]),
            "oracle_value_column": value_column,
            "label_table": label_path.name,
            "label_table_sha256": label_sha256,
            "n_labeled": int(len(assay_labels)),
            "n_scored": int(scored_rows),
            "n_intersection": int(len(joined)),
            "n_unmatched_label_rows": int(len(unmatched)),
            "unmatched_label_keys": unmatched,
            "n_wt_mismatches": int(len(mismatches)),
            "wt_mismatch_rows": mismatches,
            "label_coverage": float(len(joined) / len(assay_labels)),
            **sequence_summary,
        }
        records.append(record)
    summary = {
        "label_table": label_path.name,
        "label_table_sha256": label_sha256,
        "oracle_value_column": value_column,
        "n_total_rows": int(len(labels)),
        "n_train_rows": int(len(train)),
        "n_train_proteins": int(train["protein_id"].nunique()),
        "n_train_clusters": int(train["cluster_id"].nunique()),
        "n_train_assays": int(len(records)),
        "n_scored_rows_for_train_proteins": int(sum(record["n_scored"] for record in records)),
        "n_intersection": int(sum(record["n_intersection"] for record in records)),
        "n_unmatched_label_rows": int(sum(record["n_unmatched_label_rows"] for record in records)),
        "wt_match_rate": float(1.0 - len(wt_mismatch_rows) / len(train)),
    }
    return records, summary


def _canonical_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def build_inventory(data_root: Path) -> dict[str, Any]:
    source_inventory = _read_json(INVENTORY_PATH)
    if source_inventory.get("data_origin") != "REAL":
        raise InventoryError("DATA_INVENTORY.json must declare data_origin REAL")
    processed = data_root / "processed"
    input_paths: dict[str, Path] = {}
    input_hashes: dict[str, str] = {}
    for name in ("features_tier1.parquet", "labels_ddg.parquet", "labels_function.parquet", "predictions.parquet"):
        input_paths[name], input_hashes[name] = _verified_table(data_root, source_inventory, name)

    feature_frame = pd.read_parquet(input_paths["features_tier1.parquet"])
    required_feature_keys = set(MUT_KEYS)
    if not required_feature_keys.issubset(feature_frame.columns):
        raise InventoryError("features_tier1.parquet is missing mutation-key columns")
    if feature_frame.duplicated(MUT_KEYS).any():
        raise InventoryError("features_tier1.parquet has duplicate mutation keys")
    if feature_frame[list(MUT_KEYS)].isna().any().any():
        raise InventoryError("features_tier1.parquet contains null mutation keys")

    model_metadata: dict[str, dict[str, Any]] = {}
    metadata_hashes: dict[str, str] = {}
    for target, path in MODEL_METADATA.items():
        metadata = _read_json(path)
        model_metadata[target] = metadata
        metadata_hashes[path.relative_to(ROOT).as_posix()] = _sha256(path)
        if metadata.get("features_sha256") != input_hashes["features_tier1.parquet"]:
            raise InventoryError(f"{path}: features_sha256 differs from verified Tier-1 table")
        if metadata.get("training_labels_sha256") != input_hashes[f"labels_{'ddg' if target == 'stability' else 'function'}.parquet"]:
            raise InventoryError(f"{path}: training_labels_sha256 differs from verified labels")

    feature_columns = list(model_metadata["stability"].get("feature_list", []))
    if feature_columns != model_metadata["function"].get("feature_list"):
        raise InventoryError("frozen stability/function feature lists differ")
    missing_features = sorted(set(feature_columns) - set(feature_frame.columns))
    if missing_features:
        raise InventoryError(f"Tier-1 feature table is missing model feature columns: {missing_features}")
    frozen_feature_overlap = sorted(set(feature_columns) & FROZEN_OUTPUTS)
    if frozen_feature_overlap:
        raise InventoryError(f"Tier-1 feature table unexpectedly contains frozen outputs: {frozen_feature_overlap}")
    feature_groups = track_l_feature_groups(feature_columns)

    ddg_path, ddg_sha = input_paths["labels_ddg.parquet"], input_hashes["labels_ddg.parquet"]
    function_path, function_sha = input_paths["labels_function.parquet"], input_hashes["labels_function.parquet"]
    ddg = pd.read_parquet(ddg_path)
    function = pd.read_parquet(function_path)
    stability_records, stability_summary = _target_inventory(
        target="stability", labels=ddg, features=feature_frame,
        label_path=ddg_path, label_sha256=ddg_sha, value_column="ddg",
    )
    function_records, function_summary = _target_inventory(
        target="function", labels=function, features=feature_frame,
        label_path=function_path, label_sha256=function_sha, value_column="score_norm",
    )
    if stability_summary["n_train_proteins"] != model_metadata["stability"].get("n_proteins"):
        raise InventoryError("stability split_id=train protein count differs from frozen model metadata")
    if function_summary["n_train_proteins"] != model_metadata["function"].get("n_proteins"):
        raise InventoryError("function split_id=train protein count differs from frozen model metadata")

    v1_config_path = ROOT / "configs/loop.yaml"
    try:
        v1_config = yaml.safe_load(v1_config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise InventoryError(f"{v1_config_path}: cannot read v1 assay assignments: {exc}") from exc
    excluded_members: set[str] = set()
    for section in ("benchmark", "case_studies"):
        for item in v1_config.get("proteins", {}).get(section, []):
            if item.get("split") in {"test", "demo_only"}:
                excluded_members.add(str(item["protein_id"]))
    stability_members = {record["protein_id"] for record in stability_records}
    function_members = {record["protein_id"] for record in function_records}
    assert_disjoint_members(stability_members, excluded_members, label="stability meta-training pool")
    assert_disjoint_members(function_members, excluded_members, label="function meta-training pool")

    predictions = pd.read_parquet(input_paths["predictions.parquet"], columns=["protein_id"])
    training_members = stability_members | function_members
    prediction_overlap = sorted(set(predictions["protein_id"].astype(str)) & training_members)
    if prediction_overlap:
        raise InventoryError(f"frozen predictions contain training-cohort proteins: {prediction_overlap[:20]}")

    candidates = _find_oof_candidates(data_root)
    oof_rows = [candidate for candidate in candidates if candidate["eligible_row_level_oof_shape"]]
    if oof_rows:
        oof_decision = {
            "available": False,
            "accepted_files": [],
            "reason": "Candidate files have row-level key/prediction/group columns but cluster-grouped OOF provenance was not verified; none accepted conservatively.",
        }
    else:
        oof_decision = {
            "available": False,
            "accepted_files": [],
            "reason": "No candidate has mutation keys, row-level prediction values, and a documented cluster-grouped fold assignment. OOF metric tables are summaries; train tables contain cv_fold but no OOF prediction column.",
        }
    max_len = _esm_max_length()
    all_records = sorted(stability_records + function_records, key=lambda row: (row["target"], row["assay_id"]))
    max_scored_length = max(record["scored_position_max"] for record in all_records)
    source_checksums = {
        "docs/loop/DATA_INVENTORY.json": _sha256(INVENTORY_PATH),
        "models/esm2_t12_35M/stability_tier1.json": metadata_hashes["models/esm2_t12_35M/stability_tier1.json"],
        "models/esm2_t12_35M/function_tier1.json": metadata_hashes["models/esm2_t12_35M/function_tier1.json"],
        "reports/model_artifact_bundle.json": _sha256(ROOT / "reports/model_artifact_bundle.json"),
        "processed/predictions.parquet": input_hashes["predictions.parquet"],
        "src/xynapse/esm_scoring.py": _sha256(ROOT / "src/xynapse/esm_scoring.py"),
    }
    dataset_checksums = {
        "processed/features_tier1.parquet": input_hashes["features_tier1.parquet"],
        "processed/labels_ddg.parquet": ddg_sha,
        "processed/labels_function.parquet": function_sha,
    }
    return {
        "schema_version": 1,
        "data_origin": "REAL",
        "dataset_ids": [f"{target}:{record['assay_id']}" for target, records in (("stability", stability_records), ("function", function_records)) for record in records],
        "data_root": str(data_root),
        "dataset_checksums": dataset_checksums,
        "source_artifact_checksums": dict(sorted(source_checksums.items())),
        "feature_table": {
            "path": "processed/features_tier1.parquet",
            "sha256": input_hashes["features_tier1.parquet"],
            "n_rows": int(len(feature_frame)),
            "columns": list(feature_frame.columns),
            "key_columns": list(MUT_KEYS),
            "key_unique": True,
            "track_l_feature_groups": feature_groups,
            "frozen_output_columns_in_table": [],
            "training_cohort_scored_rows": int(sum(record["n_scored"] for record in all_records)),
            "max_scored_sequence_length": int(max_scored_length),
            "esm_max_length_from_source": int(max_len),
            "positions_truncated_by_context_limit": bool(max_scored_length > max_len),
        },
        "target_summaries": {"stability": stability_summary, "function": function_summary},
        "assays": all_records,
        "frozen_model_membership": {
            "stability_metadata_n_proteins": int(model_metadata["stability"]["n_proteins"]),
            "function_metadata_n_proteins": int(model_metadata["function"]["n_proteins"]),
            "stability_train_proteins": len(stability_members),
            "function_train_proteins": len(function_members),
            "stability_train_clusters": int(stability_summary["n_train_clusters"]),
            "function_train_clusters": int(function_summary["n_train_clusters"]),
            "training_prediction_overlap": prediction_overlap,
            "excluded_test_and_case_study_proteins": sorted(excluded_members),
        },
        "oof_anchor_decision": {
            **oof_decision,
            "track_l_anchor_columns": feature_groups["anchors"],
            "candidate_files": candidates,
        },
        "numbering_integrity": {
            "sequence_source": "per-position wt consensus reconstructed from the verified Tier-1 pool; sequence strings are not exported",
            "transform": "none",
            "stability_wt_match_rate": stability_summary["wt_match_rate"],
            "function_wt_match_rate": function_summary["wt_match_rate"],
            "mismatch_rows": [record for record in all_records if record["n_wt_mismatches"]],
        },
    }


def render_spec(inventory: dict[str, Any]) -> str:
    feature_columns = inventory["feature_table"]["track_l_feature_groups"]["residual"]
    features = ", ".join(f"`{name}`" for name in feature_columns)
    return f"""# Lab Loop v2 specification

Status: frozen for implementation by the V1 data-inventory gate. Real column and anchor decisions below are generated from `DATA_INVENTORY_V2.json`.

## Verified data contract

- Stability oracle value: `ddg` from `processed/labels_ddg.parquet`.
- Function oracle value: `score_norm` from `processed/labels_function.parquet`, matching the v1 real-assay loader in `scripts/run_loop_benchmark.py`.
- Mutation key: `protein_id`, `position`, `wt`, `mut`; positions are one-based. The Tier-1 pool is the checked-in `features_tier1.parquet`, joined by the full mutation key.
- Track L uses `esm_llr` as its only anchor because no row-level cluster-grouped OOF prediction table passed the verification requirements. The remaining verified Tier-1 feature columns are label-free residuals: {features}.
- `ddg_pred`, `p_impact`, and their transforms are excluded from training-cohort feature matrices under R14. The saved inventory records the source table hashes, exact label/pool intersections, per-assay WT checks, and OOF search evidence.

## Feature groups and assay model

For each assay, candidate-pool-only statistics standardize features without using labels. Let `A` be the Track L anchor group and `R` the label-free residual group; `M = A ∪ R`. Position effects are assay-specific with `u ~ N(0, τ_P⁻¹ K)`, `K_ij = exp(-|i-j|/ell)`, and are represented as `u = C z`, `C Cᵀ = K + 1e-8 I`. The intercept has diffuse precision `1e-6`.

For assay `a`, the standardized response is

`y_a = b_a·1 + X_a (s_a θ + δ_a) + Z_a z_a + ε_a`, with `ε_a ~ N(0, σ² I)`.

`s_a ∈ {{+1, -1}}` is latent, with `P(s_a=+1)=π`; `+1` means the assay value increases with canonical `esm_llr`. `θ` is shared across permitted meta-training assays. `δ_a` has group-specific Gaussian precision for A and R; position effects use shared precision `τ_P`. Stability's project `ddg` sign convention and function's assay score are translated only at the UI layer; the orientation convention above is never changed.

## Meta-training and deployment

Fit separate stability and function priors. Assay responses are z-scored using the full assay during meta-training. `fit_meta` must reject any included assay whose protein or cluster is in the evaluation exclusion sets. Training-cohort frozen predictions are in-sample and are never anchors; Track L uses `esm_llr` unless a separately verified OOF anchor is added in a later committed decision.

At deployment, use labelled-response robust standardization only after the configured minimum label count; below it, preserve prior weights and use scale-free selection. The strict v2 YAML loader rejects unknown keys and supplies the registered posterior-update, orientation, EM, LOO, interval, and strategy defaults.

## Posterior, selection, and calibration

For each orientation, compute conjugate Gaussian posteriors and log evidence with Cholesky solves and logged jitter escalation. EM updates the shared mean, group precisions, noise variance, and orientation probability; likelihood monotonicity and the canonical-anchor sign convention are asserted.

Parallel Thompson sampling uses independent hash-derived RNG streams per batch slot. Each slot draws an orientation/component and posterior parameters, then selects its best unselected candidate. No separate explore fraction or UCB term is used by `v2_full`. Optional position caps and the registered UCB, no-position, no-meta, and no-mixture ablations share the same pool/label interface.

Direction is reported as posterior `P(s=+1 | data)` with the configured resolved/ambiguous/insufficient states. LOO residual inflation affects interval variance only, not acquisition. Mixture intervals are obtained by numerical inversion of the mixture CDF. Coverage and orientation reliability are empirical reports, not promises.

## Scope and evidence

The verified training-cohort inventory contains {inventory['target_summaries']['stability']['n_train_assays']} stability assays and {inventory['target_summaries']['function']['n_train_assays']} function assays; per-assay pool sizes and coverage live in `DATA_INVENTORY_V2.json`. Held-out v1 assays and PTEN/TP53 case studies are exploratory only. No synthetic data, network inference, model retraining, or clinical claims are part of this specification.

Predictions are computational hypotheses, not experimental findings.
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", help="real-data root containing processed/")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/loop/v2/DATA_INVENTORY_V2.json")
    parser.add_argument("--spec", type=Path, default=ROOT / "docs/loop/v2/SPEC_V2.md")
    args = parser.parse_args(argv)
    source_inventory = _read_json(INVENTORY_PATH)
    data_root = _resolve_data_root(args.data_root, source_inventory)
    result = build_inventory(data_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.spec.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(_canonical_json(result))
    args.spec.write_text(render_spec(result), encoding="utf-8")
    print(json.dumps({
        "inventory_json": str(args.output),
        "spec_markdown": str(args.spec),
        "stability_assays": result["target_summaries"]["stability"]["n_train_assays"],
        "function_assays": result["target_summaries"]["function"]["n_train_assays"],
        "oof_anchor_available": result["oof_anchor_decision"]["available"],
        "status": "PASS",
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except InventoryError as exc:
        print(f"loop_v2_inventory: {exc}", file=sys.stderr)
        raise SystemExit(2)
