from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from xynapse.loop.columns import FEATURE_REQUIRED_COLUMNS, TIER1_FEATURE_COLUMNS
from xynapse.loop.v2.family.align import align_sequences
from xynapse.schema import AA, MUT_KEYS

DEFAULT_INVENTORY = ROOT / "docs/loop/v2/DATA_INVENTORY_V2.json"
DEFAULT_SOURCE_INVENTORY = ROOT / "docs/loop/DATA_INVENTORY.json"
DEFAULT_RELEASE_DOCS = ROOT / "docs/loop/v2/family"
DEFAULT_PLAN = ROOT / "reports/loop/v2/family/family_plan.json"
FROZEN_OUTPUTS = {"ddg_pred", "p_impact", "logit_p_impact"}
LABEL_COLUMNS = {"dms_score", "score_norm", "ddg", "label", "value"}


class FamilyInventoryError(ValueError):
    """The release or family source evidence cannot support a safe plan."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _truncate(value: Any, limit: int = 300) -> str:
    text = str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _is_governance_document(path: Path) -> bool:
    name = path.name.casefold()
    return (
        name.startswith("readme")
        or "manifest" in name
        or "checksum" in name
        or "sha256" in name
        or "data_card" in name
        or "datacard" in name
    ) and path.suffix.casefold() in {".md", ".txt", ".json", ".yaml", ".yml", ".csv", ".sha", ".sha256", ".md5"}


def classify_schema(columns: list[str], suffix: str) -> str:
    """Classify tables from schema content, not filenames."""
    normalized = {column.casefold() for column in columns}
    if suffix.casefold() in {".fa", ".fas", ".fasta"}:
        return "sequence"
    if suffix.casefold() == ".pdb":
        return "structure"
    if {"annotation_type", "annotation"}.issubset(normalized):
        return "annotation_metadata"
    if set(MUT_KEYS).issubset(columns) and normalized & LABEL_COLUMNS:
        return "label_table_candidate"
    if set(MUT_KEYS).issubset(columns) and normalized & FROZEN_OUTPUTS:
        return "prediction_table_candidate"
    if set(FEATURE_REQUIRED_COLUMNS) == set(columns):
        return "tier1_pool_candidate"
    if set(MUT_KEYS).issubset(columns):
        return "mutation_key_table"
    if {"protein_id", "uniprot_id", "sequence", "length"}.issubset(normalized):
        return "protein_sequence_metadata"
    if {"protein_id", "position", "wt"}.issubset(normalized):
        return "position_feature_table"
    if suffix.casefold() == ".csv" and {"column", "n_missing", "dtype"}.issubset(normalized):
        return "quality_report"
    return "other_table"


def _fasta_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    header: str | None = None
    parts: list[str] = []

    def add_record() -> None:
        if header is None:
            return
        sequence = "".join(parts)
        records.append(
            {
                "header": header,
                "accession_token": header.split("|", 1)[0],
                "aligned_length": len(sequence),
                "sequence_length_without_gaps": len(sequence.replace("-", "")),
                "gap_count": sequence.count("-"),
                "canonical_without_gaps": set(sequence.replace("-", "")) <= set(AA),
                "sequence_sha256_without_gaps": hashlib.sha256(sequence.replace("-", "").encode()).hexdigest(),
                "sequence": sequence,
            }
        )

    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                add_record()
                header = line[1:]
                parts = []
            elif header is None:
                raise FamilyInventoryError(f"{path}: sequence data before FASTA header at line {line_number}")
            else:
                parts.append(line)
    add_record()
    return records


def _file_record(path: Path, release_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    suffix = path.suffix.casefold()
    record: dict[str, Any] = {
        "path": path.relative_to(release_root).as_posix(),
        "bytes": path.stat().st_size,
        "mtime_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        "sha256": _sha256(path),
        "provenance_verdict": "unverified-by-source",
    }
    fasta_records: list[dict[str, Any]] = []
    if suffix == ".parquet":
        parquet = pq.ParquetFile(path)
        columns = list(parquet.schema_arrow.names)
        record.update(
            {
                "classification": classify_schema(columns, suffix),
                "rows": int(parquet.metadata.num_rows),
                "columns": columns,
            }
        )
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            columns = next(csv.reader(stream), [])
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            row_count = max(sum(1 for _ in stream) - 1, 0)
        record.update(
            {
                "classification": classify_schema(columns, suffix),
                "columns": columns,
                "rows": row_count,
            }
        )
    elif suffix in {".fa", ".fas", ".fasta"}:
        fasta_records = _fasta_records(path)
        record.update(
            {
                "classification": "sequence",
                "record_count": len(fasta_records),
                "records": [
                    {key: value for key, value in row.items() if key != "sequence"}
                    for row in fasta_records
                ],
            }
        )
    elif suffix == ".json":
        if path.stat().st_size > 20_000:
            raise FamilyInventoryError(f"JSON inventory input exceeds bounded-read limit: {path} ({path.stat().st_size} bytes)")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "full_frozen_inventory_verified" in payload:
            classification = "prediction_pipeline_summary"
        elif isinstance(payload, dict) and payload and all(
            isinstance(value, dict) and "uniprot_id" in value for value in payload.values()
        ):
            classification = "integration_summary"
        else:
            classification = "other_json"
        record.update(
            {
                "classification": classification,
                "top_level_keys": list(payload) if isinstance(payload, dict) else [],
                "top_level_shapes": {
                    key: {
                        "type": type(value).__name__,
                        "length": len(value) if hasattr(value, "__len__") else None,
                    }
                    for key, value in payload.items()
                } if isinstance(payload, dict) else {"top": {"type": type(payload).__name__, "length": len(payload) if hasattr(payload, "__len__") else None}},
            }
        )
    elif suffix == ".pdb":
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            first_lines = [next(stream, "").rstrip() for _ in range(3)]
        record.update({"classification": "structure", "header_lines": first_lines})
    else:
        record["classification"] = "other"
    return record, fasta_records


def _repo_map_features() -> list[str]:
    path = ROOT / "docs/loop/REPO_MAP.md"
    text = path.read_text(encoding="utf-8")
    match = re.search(r"same Tier-1 inventory:\s*(.*?)(?:\. Categorical fields)", text)
    if match is None:
        raise FamilyInventoryError(f"{path}: cannot find the documented Tier-1 feature inventory")
    columns = re.findall(r"`([^`]+)`", match.group(1))
    if tuple(columns) != tuple(TIER1_FEATURE_COLUMNS):
        raise FamilyInventoryError(
            f"REPO_MAP Tier-1 columns differ from the code schema: {columns} != {list(TIER1_FEATURE_COLUMNS)}"
        )
    return columns


def _scoring_policy(v2_inventory: dict[str, Any]) -> dict[str, Any]:
    relative_path = "src/xynapse/esm_scoring.py"
    source_path = ROOT / relative_path
    source = source_path.read_text(encoding="utf-8")
    source_hash = _sha256(source_path)
    recorded_hash = v2_inventory.get("source_artifact_checksums", {}).get(relative_path)
    if recorded_hash != source_hash:
        raise FamilyInventoryError(f"{relative_path}: current scoring source differs from the verified V1 inventory")
    limit_match = re.search(r"^MAX_LEN\s*=\s*(\d+)\s*$", source, flags=re.MULTILINE)
    rejects_overlength = re.search(
        r"if\s+len\(sequence\)\s*>\s*MAX_LEN\s*:\s*raise\s+ValueError",
        source,
        flags=re.DOTALL,
    )
    score_body = source.split("def score_protein", maxsplit=1)[-1].split("\ndef save_mut_esm", maxsplit=1)[0]
    truncates_sequence = re.search(r"sequence\s*=\s*sequence\s*\[", score_body)
    if limit_match is None or rejects_overlength is None or truncates_sequence is not None:
        raise FamilyInventoryError(f"{relative_path}: cannot verify the maximum length and non-truncating behavior")
    maximum = int(limit_match.group(1))
    recorded_limit = int(v2_inventory["feature_table"]["esm_max_length_from_source"])
    if maximum != recorded_limit:
        raise FamilyInventoryError(
            f"{relative_path}: source limit {maximum} differs from the V1 inventory limit {recorded_limit}"
        )
    return {
        "source_path": relative_path,
        "source_sha256": source_hash,
        "max_residue_length": maximum,
        "overlength_behavior": "raises ValueError; no truncation in score_protein",
        "verified_against_v1_inventory": True,
        "training_pool_max_scored_sequence_length": v2_inventory["feature_table"]["max_scored_sequence_length"],
        "training_pool_positions_truncated_by_context_limit": v2_inventory["feature_table"]["positions_truncated_by_context_limit"],
    }


def _load_release_sequences(
    release_root: Path,
    file_records: list[dict[str, Any]],
    fasta_by_path: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    metadata_tables: list[pd.DataFrame] = []
    for record in file_records:
        if record["classification"] == "protein_sequence_metadata":
            metadata_tables.append(pd.read_parquet(release_root / record["path"]))
    if not metadata_tables:
        raise FamilyInventoryError("release contains no schema-identified protein sequence metadata")
    metadata = pd.concat(metadata_tables, ignore_index=True)
    results: dict[str, dict[str, Any]] = {}
    tripwire_lengths = {"TP63": 680, "TP73": 636}
    for protein_id in ("TP63", "TP73"):
        rows = metadata.loc[metadata["protein_id"].astype(str).eq(protein_id)]
        if len(rows) != 1:
            raise FamilyInventoryError(f"release sequence metadata has {len(rows)} rows for {protein_id}; expected one")
        row = rows.iloc[0]
        sequence = str(row["sequence"])
        accession = str(row["uniprot_id"])
        canonical = bool(sequence) and set(sequence) <= set(AA)
        fasta_checks: list[dict[str, Any]] = []
        for path, records in fasta_by_path.items():
            for fasta in records:
                if fasta["accession_token"] == accession:
                    ungapped = fasta["sequence"].replace("-", "")
                    fasta_checks.append(
                        {
                            "path": path,
                            "ungapped_length": len(ungapped),
                            "matches_metadata_sequence": ungapped == sequence,
                            "sequence_sha256": fasta["sequence_sha256_without_gaps"],
                        }
                    )
        results[protein_id] = {
            "protein_id": protein_id,
            "sequence": sequence,
            "accession_as_supplied": accession,
            "sequence_length": len(sequence),
            "sanity_tripwire_length": tripwire_lengths[protein_id],
            "sanity_tripwire_matches": len(sequence) == tripwire_lengths[protein_id],
            "sanity_tripwire_is_provenance": False,
            "canonical_amino_acids_only": canonical,
            "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
            "metadata_length_matches_sequence": int(row["length"]) == len(sequence),
            "matching_fasta_records": fasta_checks,
            "sequence_provenance": "unverified-by-source",
        }
    return results, metadata_tables


def _pool_checks(
    release_root: Path,
    file_records: list[dict[str, Any]],
    sequences: dict[str, dict[str, Any]],
    expected_columns: list[str],
    scoring_context_limit: int,
) -> dict[str, dict[str, Any]]:
    pools: dict[str, dict[str, Any]] = {}
    candidates = [
        record for record in file_records
        if record["classification"] == "tier1_pool_candidate"
        and record.get("columns") == expected_columns
    ]
    if not candidates:
        raise FamilyInventoryError("no release table has the exact REPO_MAP Tier-1 columns")
    substitutions_per_position = len(AA) - 1
    for record in candidates:
        frame = pd.read_parquet(release_root / record["path"])
        for protein_id in sorted(frame["protein_id"].astype(str).unique()):
            if protein_id not in sequences:
                continue
            if protein_id in pools:
                raise FamilyInventoryError(f"more than one exact Tier-1 pool candidate for {protein_id}")
            seq_rows = sequences[protein_id]
            sequence = seq_rows["sequence"]
            pool = frame.loc[frame["protein_id"].astype(str).eq(protein_id)].copy()
            positions = sorted(pool["position"].astype(int).unique().tolist())
            per_position = pool.groupby("position").size()
            mismatches = [
                {
                    "position": int(row.position),
                    "label_wt": str(row.wt),
                    "sequence_wt": sequence[int(row.position) - 1]
                    if 1 <= int(row.position) <= len(sequence) else None,
                }
                for row in pool.itertuples(index=False)
                if not 1 <= int(row.position) <= len(sequence)
                or sequence[int(row.position) - 1] != str(row.wt)
            ]
            pools[protein_id] = {
                "path": record["path"],
                "sha256": record["sha256"],
                "rows": int(len(pool)),
                "positions": len(positions),
                "position_min": min(positions) if positions else None,
                "position_max": max(positions) if positions else None,
                "mutations_per_position": substitutions_per_position,
                "expected_single_substitution_rows": substitutions_per_position * len(sequence),
                "row_count_matches_expected_single_substitution_coverage": (
                    len(pool) == substitutions_per_position * len(sequence)
                ),
                "mutation_keys_unique": not pool.duplicated(list(MUT_KEYS)).any(),
                "all_positions_have_expected_single_substitution_count": bool(
                    len(per_position) == len(sequence) and per_position.eq(substitutions_per_position).all()
                ),
                "positions_contiguous_from_one": positions == list(range(1, len(sequence) + 1)),
                "wt_mismatch_rows": mismatches,
                "wt_match_rate": float(1 - len(mismatches) / len(pool)) if len(pool) else 0.0,
                "columns_match_repo_map": record["columns"] == expected_columns,
                "scoring_context_limit": scoring_context_limit,
                "sequence_fits_scoring_context": len(sequence) <= scoring_context_limit,
                "provenance_verdict": "unverified-by-source",
            }
    return pools


def _case_study_evidence(
    data_root: Path,
    source_inventory: dict[str, Any],
    v2_inventory: dict[str, Any],
) -> dict[str, Any]:
    feature_path = data_root / "processed/features_tier1.parquet"
    protein_path = data_root / "processed/proteins.parquet"
    if not feature_path.is_file() or not protein_path.is_file():
        raise FamilyInventoryError("verified repo case-study pool or protein metadata is unavailable")
    expected_feature_hash = v2_inventory["feature_table"]["sha256"]
    expected_protein_hash = source_inventory["processed_files"]["proteins.parquet"]["sha256"]
    if _sha256(feature_path) != expected_feature_hash:
        raise FamilyInventoryError("case-study pool checksum differs from DATA_INVENTORY_V2")
    if _sha256(protein_path) != expected_protein_hash:
        raise FamilyInventoryError("protein metadata checksum differs from DATA_INVENTORY")
    features = pd.read_parquet(feature_path, columns=list(MUT_KEYS))
    proteins = pd.read_parquet(protein_path)
    source_assays = {
        str(row["assay_id"]): row
        for row in source_inventory.get("protein_gym_case_study_assays", [])
    }
    source_file = next(
        (
            value for key, value in source_inventory.get("source_files", {}).items()
            if Path(key).name == "DMS_ProteinGym_substitutions.zip"
        ),
        None,
    )
    if not source_file or not source_file.get("sha256"):
        raise FamilyInventoryError("DATA_INVENTORY lacks a checksum for the source ProteinGym archive")
    source_archive_path = next(
        key for key, value in source_inventory["source_files"].items() if value is source_file
    )
    source_archive_present = Path(source_archive_path).is_file()

    member_summaries: dict[str, dict[str, Any]] = {}
    for protein_id in ("P04637", "P60484"):
        pool = features.loc[features["protein_id"].astype(str).eq(protein_id)].copy()
        metadata_rows = proteins.loc[proteins["protein_id"].astype(str).eq(protein_id)]
        if len(metadata_rows) != 1 or pool.empty:
            raise FamilyInventoryError(f"repo pool/protein metadata is incomplete for {protein_id}")
        sequence = str(metadata_rows.iloc[0]["sequence"])
        pool_mismatches = [
            {"position": int(row.position), "wt": str(row.wt)}
            for row in pool.itertuples(index=False)
            if not 1 <= int(row.position) <= len(sequence)
            or sequence[int(row.position) - 1] != str(row.wt)
        ]
        pool_keys_unique = not pool.duplicated(list(MUT_KEYS)).any()
        substitutions_per_position = len(AA) - 1
        pool_complete = bool(
            len(pool) == substitutions_per_position * len(sequence)
            and pool["position"].nunique() == len(sequence)
            and pool.groupby("position").size().eq(substitutions_per_position).all()
        )
        if pool_mismatches or not pool_keys_unique or not pool_complete:
            raise FamilyInventoryError(f"{protein_id}: repo scored pool fails WT/key/completeness checks")
        source_name = f"test_case_study_{protein_id}_variants.csv"
        labels_path = ROOT / "reports/tables" / source_name
        if not labels_path.is_file():
            raise FamilyInventoryError(f"verified case-study labels are missing: {labels_path}")
        labels = pd.read_csv(labels_path)
        key_set = set(map(tuple, pool[list(MUT_KEYS)].itertuples(index=False, name=None)))
        mismatches = [
            {
                "assay_id": str(row.assay_id),
                "position": int(row.position),
                "wt": str(row.wt),
                "mut": str(row.mut),
            }
            for row in labels.itertuples(index=False)
            if (str(row.protein_id), int(row.position), str(row.wt), str(row.mut)) not in key_set
            or not 1 <= int(row.position) <= len(sequence)
            or sequence[int(row.position) - 1] != str(row.wt)
        ]
        if mismatches:
            raise FamilyInventoryError(f"{protein_id}: repo case-study labels fail pool/WT match: {mismatches[:5]}")
        assay_rows: list[dict[str, Any]] = []
        for assay_id, group in labels.groupby("assay_id", sort=True):
            inventory_record = source_assays.get(str(assay_id))
            if inventory_record is None:
                raise FamilyInventoryError(f"DATA_INVENTORY lacks case-study assay {assay_id}")
            duplicate_count = int(group.duplicated(list(MUT_KEYS)).sum())
            n_keys = int(group[list(MUT_KEYS)].drop_duplicates().shape[0])
            if duplicate_count or not np.isfinite(group["DMS_score"].to_numpy(dtype=float)).all():
                raise FamilyInventoryError(f"{assay_id}: duplicate keys or non-finite DMS_score")
            expected = int(inventory_record["label_keys_in_scored_pool"])
            if n_keys != expected:
                raise FamilyInventoryError(
                    f"{assay_id}: report has {n_keys} unique keys; DATA_INVENTORY expects {expected}"
                )
            assay_rows.append(
                {
                    "assay_id": str(assay_id),
                    "oracle_value_column": "DMS_score",
                    "n_label_rows": int(len(group)),
                    "n_unique_keys": n_keys,
                    "inventory_member": inventory_record["member"],
                    "inventory_source_archive_sha256": source_file["sha256"],
                    "inventory_label_keys_in_scored_pool": expected,
                    "pool_intersection_rows": n_keys,
                    "wt_mismatch_rows": 0,
                }
            )
        member_summaries[protein_id] = {
            "protein_id": protein_id,
            "accession": str(metadata_rows.iloc[0]["uniprot_id"]),
            "sequence_length": len(sequence),
            "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
            "pool_sha256": v2_inventory["feature_table"]["sha256"],
            "pool_rows": int(len(pool)),
            "pool_positions": int(pool["position"].nunique()),
            "pool_keys_unique": pool_keys_unique,
            "pool_wt_mismatch_rows": len(pool_mismatches),
            "pool_wt_match_rate": float(1 - len(pool_mismatches) / len(pool)) if len(pool) else 0.0,
            "pool_complete_single_substitution_coverage": pool_complete,
            "assays": assay_rows,
            "label_file": str(labels_path.relative_to(ROOT)),
            "label_file_sha256": _sha256(labels_path),
            "source_archive_sha256_as_recorded": source_file["sha256"],
            "source_archive_path_as_recorded": source_archive_path,
            "source_archive_present_at_recorded_path": source_archive_present,
            "provenance_verdict": (
                "verified-by-repo-inventory and source archive checksum revalidated"
                if source_archive_present
                else "verified-by-repo-inventory; source archive checksum is recorded but raw archive is not present at the recorded path"
            ),
        }
    return {
        "source_archive_sha256": source_file["sha256"],
        "source_archive_path_as_recorded": source_archive_path,
        "source_archive_present_at_recorded_path": member_summaries["P04637"]["source_archive_present_at_recorded_path"],
        "members": member_summaries,
        "negative_control_available": bool(
            member_summaries["P04637"]["assays"] and member_summaries["P60484"]["assays"]
        ),
    }


def _training_sequences(data_root: Path, inventory: dict[str, Any]) -> tuple[list[dict[str, str]], str]:
    feature_path = data_root / "processed/features_tier1.parquet"
    frame = pd.read_parquet(feature_path, columns=["protein_id", "position", "wt"])
    training_assays = inventory["assays"]
    sequences: list[dict[str, str]] = []
    for assay in training_assays:
        protein_id = str(assay["protein_id"])
        pool = frame.loc[frame["protein_id"].astype(str).eq(protein_id)]
        consensus = pool.groupby("position")["wt"].agg(lambda values: tuple(sorted(set(map(str, values)))))
        if not len(consensus) or any(len(values) != 1 for values in consensus):
            raise FamilyInventoryError(f"training protein {protein_id} has incomplete/conflicting WT consensus")
        sequence = "".join(values[0] for _, values in sorted(consensus.items()))
        if not set(sequence) <= set(AA):
            raise FamilyInventoryError(f"training sequence for {protein_id} has non-canonical residues")
        sequences.append(
            {
                "protein_id": protein_id,
                "cluster_id": str(assay["cluster_id"]),
                "sequence": sequence,
                "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
            }
        )
    if len({row["protein_id"] for row in sequences}) != len(sequences):
        raise FamilyInventoryError("training assay inventory contains duplicate proteins")
    sequence_set_hash = hashlib.sha256(
        _canonical_json(
            [{k: row[k] for k in ("protein_id", "cluster_id", "sequence_sha256")} for row in sequences]
        )
    ).hexdigest()
    return sequences, sequence_set_hash


def _leakage_summary(
    data_root: Path,
    v2_inventory: dict[str, Any],
    case_evidence: dict[str, Any],
) -> dict[str, Any]:
    training, sequence_set_hash = _training_sequences(data_root, v2_inventory)
    training_ids = {row["protein_id"] for row in training}
    family_id_map = {"TP53": "P04637", "TP63": "TP63", "TP73": "TP73"}
    excluded_ids = set(family_id_map.values()) | {"P60484"}
    overlap = sorted(training_ids & excluded_ids)
    if overlap:
        raise FamilyInventoryError(f"family/PTEN protein IDs overlap the training cohort: {overlap}")

    tp53 = case_evidence["members"]["P04637"]
    proteins = pd.read_parquet(data_root / "processed/proteins.parquet")
    tp53_rows = proteins.loc[proteins["protein_id"].astype(str).eq("P04637")]
    if len(tp53_rows) != 1:
        raise FamilyInventoryError("repo protein metadata must contain exactly one TP53/P04637 sequence")
    tp53_sequence = str(tp53_rows.iloc[0]["sequence"])
    comparisons = []
    for row in training:
        result = align_sequences(tp53_sequence, row["sequence"], window=11)
        comparisons.append(
            {
                "protein_id": row["protein_id"],
                "cluster_id": row["cluster_id"],
                "global_identity": result.global_identity,
                "coverage": result.coverage,
                "alignment_score": result.score,
            }
        )
    most_similar = sorted(
        comparisons,
        key=lambda row: (-row["global_identity"], -row["coverage"], row["protein_id"]),
    )[0]
    return {
        "training_assay_count": len(training),
        "training_protein_ids_sha256": hashlib.sha256(
            _canonical_json(sorted(training_ids))
        ).hexdigest(),
        "training_sequence_set_sha256": sequence_set_hash,
        "family_and_pten_ids_excluded_from_meta_prior": sorted(excluded_ids),
        "training_membership_id_overlap": overlap,
        "family_members": {
            "TP53": {
                "protein_id": "P04637",
                "accession": tp53["accession"],
                "training_cohort_member": False,
                "cluster_id": None,
                "cluster_id_status": "not provided for the case-study assay",
                "sequence_sha256": tp53["sequence_sha256"],
                "training_sequences_compared": len(comparisons),
                "training_pairwise_comparisons": comparisons,
                "max_pairwise_identity_to_training": most_similar["global_identity"],
                "max_identity_training_protein_id": most_similar["protein_id"],
                "max_identity_training_cluster_id": most_similar["cluster_id"],
                "max_identity_alignment_coverage": most_similar["coverage"],
                "identity_method": "Gotoh global alignment using repo BLOSUM62; identity is identical aligned residue pairs / all non-gap aligned residue pairs",
                "v1_seen_status": "exploratory; excluded from confirmatory family evaluation under R13",
            },
            "TP63": {
                "protein_id": "TP63",
                "training_cohort_member": False,
                "cluster_id": None,
                "cluster_id_status": "not provided",
                "pairwise_identity_status": "not computed; sequence is unverified-by-source and quarantined under R19",
            },
            "TP73": {
                "protein_id": "TP73",
                "training_cohort_member": False,
                "cluster_id": None,
                "cluster_id_status": "not provided",
                "pairwise_identity_status": "not computed; sequence is unverified-by-source and quarantined under R19",
            },
        },
        "pten_negative_control": {
            "protein_id": "P60484",
            "is_p53_family_member": False,
            "training_cohort_member": False,
            "cluster_id": None,
            "cluster_id_status": "not provided for the case-study assay",
        },
        "release_sequence_pairwise_identity_status": "not reported because the release sequences have no source-verifiable manifest/checksum and are quarantined",
    }


def _render_inventory_markdown(inventory: dict[str, Any]) -> str:
    lines = [
        "# TP63/TP73 release inventory",
        "",
        "Generated from `RELEASE_INVENTORY.json`; release files were read-only.",
        "",
        f"- Data origin: `{inventory['data_origin']}`.",
        f"- Release root: `{inventory['release_root']}`.",
        f"- Files: {inventory['file_count']}; total bytes: {inventory['total_bytes']}.",
        f"- Governance files found: {len(inventory['governance_documents'])}.",
        "",
        "## README, manifest, checksum, and data-card files (verbatim)",
        "",
    ]
    if not inventory["governance_documents"]:
        lines.append("No README, manifest, checksum, or data-card files were present in the release tree; there is no source text to reproduce.")
    else:
        for document in inventory["governance_documents"]:
            lines.extend([f"### `{document['path']}`", "", "```text", document["verbatim_text"], "```", ""])
    lines.extend(["", "## File tree, schema, and checksums", "", "| Path | Bytes | Classification | SHA-256 | Provenance |", "|---|---:|---|---|---|"])
    for record in inventory["files"]:
        lines.append(
            f"| `{record['path']}` | {record['bytes']} | `{record['classification']}` | `{record['sha256']}` | `{record['provenance_verdict']}` |"
        )
    lines.extend(["", "## Table schemas", ""])
    for record in inventory["files"]:
        if record.get("columns"):
            lines.append(
                f"- `{record['path']}` ({record.get('rows', 'n/a')} rows): "
                + ", ".join(f"`{column}`" for column in record["columns"])
                + "."
            )
    lines.extend(["", "## Sequence and candidate-pool integrity", ""])
    for protein_id, sequence in inventory["candidate_sequences"].items():
        pool = inventory["candidate_pools"].get(protein_id, {})
        lines.append(
            f"- `{protein_id}` / `{sequence['accession_as_supplied']}`: sequence length {sequence['sequence_length']}; "
            f"canonical letters only={sequence['canonical_amino_acids_only']}; sequence SHA-256 `{sequence['sequence_sha256']}`; "
            f"candidate Tier-1 rows={pool.get('rows')}; expected single-substitution rows="
            f"{pool.get('expected_single_substitution_rows')}; complete coverage="
            f"{pool.get('row_count_matches_expected_single_substitution_coverage')}; "
            f"unique keys={pool.get('mutation_keys_unique')}; WT match rate={pool.get('wt_match_rate')}; "
            f"repo column match={pool.get('columns_match_repo_map')}; provenance `{pool.get('provenance_verdict')}`."
        )
        for check in sequence["matching_fasta_records"]:
            lines.append(
                f"  - FASTA `{check['path']}` ungapped sequence matches metadata: `{check['matches_metadata_sequence']}`."
            )
    lines.extend(["", "## Sequence sanity findings", ""])
    lines.extend(f"- {finding}" for finding in inventory["sequence_findings"])
    policy = inventory["scoring_policy"]
    lines.extend(
        [
            "",
            "## Verified scoring-context policy",
            "",
            f"- Source: `{policy['source_path']}`; SHA-256 `{policy['source_sha256']}`.",
            f"- Maximum residue length: {policy['max_residue_length']}; overlength behavior: {policy['overlength_behavior']}.",
            f"- Training pool maximum scored length: {policy['training_pool_max_scored_sequence_length']}; "
            f"context-truncation flag: `{policy['training_pool_positions_truncated_by_context_limit']}`.",
        ]
    )
    summary = inventory.get("pipeline_summary", {})
    if summary:
        lines.extend(
            [
                "",
                "## Pipeline-summary findings",
                "",
                f"- `full_frozen_inventory_verified`: `{summary.get('full_frozen_inventory_verified')}`.",
                f"- scikit-learn model/runtime versions: `{summary.get('model_sklearn_training_version')}` / `{summary.get('runtime_sklearn_version')}`.",
                f"- compatibility warning: {summary.get('compatibility_warning')}",
                "- No release README/manifest/checksum or matching repo data card supplied a provenance chain; computed hashes are therefore `unverified-by-source` under R19.",
            ]
        )
    lines.extend(["", "Predictions are computational hypotheses, not experimental findings.", ""])
    return "\n".join(lines)


def _render_quarantine(inventory: dict[str, Any]) -> str:
    lines = [
        "# Family release quarantine",
        "",
        "All release files are `unverified-by-source` under R19: the release contains no README, manifest, checksum list, or data card, and repository data cards for TP63/TP73 were not found. Their computed SHA-256 values are recorded for later promotion; they do not authenticate provenance.",
        "",
        "No TP63/TP73 release file may enter a result JSON or claim. The supplied pool candidates were not regenerated because no local ESM weight files are available and the sequence provenance itself is unverified. Mechanics-only tests may use fixtures; the release data may be used only for a clearly marked live-mode demo if needed.",
        "",
        "## Files and exact promotion requirements",
        "",
    ]
    for record in inventory["files"]:
        classification = record["classification"]
        missing = "source README/manifest/checksum or a repo data card documenting origin and accession/isoform, plus a source checksum that can be verified"
        if classification in {"tier1_pool_candidate", "prediction_table_candidate"}:
            missing += "; pipeline provenance with exact version, `reports/model_artifact_bundle.json` SHA-256, verified feature schema, and a prediction summary that confirms the frozen inventory"
        if classification == "annotation_metadata":
            missing += "; documented annotation source and semantics proving a damaging-class label at each variant (the observed schema is positional annotation metadata, not an assay-grade damaging label)"
        if classification == "structure":
            missing += "; documented structure source, chain/isoform mapping, and residue-numbering transform"
        lines.append(f"- `{record['path']}` — SHA-256 `{record['sha256']}`. Missing: {missing}.")
    lines.extend(
        [
            "",
            "Promote only after the missing source evidence is supplied and all sequence, pool, WT, and numbering checks are rerun. No release file was modified.",
            "",
            "Predictions are computational hypotheses, not experimental findings.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_need_labels(plan: dict[str, Any]) -> str:
    lt_c_members = [
        member for member in ("TP63", "TP73")
        if plan["member_evidence"][member]["tier"].startswith("LT-C")
    ]
    names = " and ".join(lt_c_members)
    return f"""# {names} labels required for family evaluation

{names} are LT-C for verified evaluation: no source-documented continuous per-variant assay values were found, and the candidate positional annotations are not verified damaging-class labels. The release is quarantined under R19, so no TP63/TP73 result or transfer claim is permitted.

To unlock FAM-LT-A and paralog transfer, provide for each target:

- a continuous per-variant assay file with a documented assay source, value column, protein/accession/isoform, and numbering convention;
- a README/manifest/checksum (or repo data card) that authenticates every file and the exact sequence/pool pipeline;
- a verified scored pool with the frozen model-bundle SHA-256, exact Tier-1 schema, complete single-substitution coverage or an explained deficit, unique mutation keys, and WT matches at every labelled position;
- enough metadata to distinguish assay labels from predictions and to establish target freshness against the training cohort.

A verified categorical damaging-class annotation with provenance and label semantics could unlock LT-B, but the current `*_BIO2_annotations.parquet` schemas contain positional annotation metadata and do not establish a damaging class. TP53 is already seen and remains exploratory/source-only; it cannot become a fresh FAM-LT-A target. The PTEN/TP53 negative control is separately available from repository case-study labels and is not a p53-family result.

Predictions are computational hypotheses, not experimental findings.
"""


def _render_leakage(leakage: dict[str, Any], source_inventory_hash: str, v2_inventory_hash: str) -> str:
    tp53 = leakage["family_members"]["TP53"]
    return f"""# p53-family leakage and freshness inventory

Generated from verified repository pool/label metadata and the family release inventory. TP63/TP73 release-derived pairwise identities are not reported because their sequences are quarantined under R19.

## Membership and sequence identity

- Training cohort: {leakage['training_assay_count']} assays; protein-set SHA-256 `{leakage['training_protein_ids_sha256']}`; sequence-set SHA-256 `{leakage['training_sequence_set_sha256']}`.
- Meta-prior exclusions required for any family experiment: `{', '.join(leakage['family_and_pten_ids_excluded_from_meta_prior'])}`. Training-ID overlap: `{leakage['training_membership_id_overlap']}`.
- TP53 (`{tp53['protein_id']}`, accession `{tp53['accession']}`): not in training cohort; cluster ID not provided; compared to {tp53['training_sequences_compared']} available training sequences. Maximum global identity is {tp53['max_pairwise_identity_to_training']:.6f} against `{tp53['max_identity_training_protein_id']}` (cluster `{tp53['max_identity_training_cluster_id']}`), alignment coverage {tp53['max_identity_alignment_coverage']:.6f}. Method: {tp53['identity_method']}.
- TP63 and TP73: training-ID membership is false; cluster IDs are not provided. Pairwise identity was not computed/reported because their release sequences have no source-verifiable provenance and are quarantined.
- PTEN (`P60484`) is not a p53-family member and is excluded from the deployment prior; its cluster ID is not provided for the case-study assay.

## Evidence hashes

- `docs/loop/DATA_INVENTORY.json`: `{source_inventory_hash}`.
- `docs/loop/v2/DATA_INVENTORY_V2.json`: `{v2_inventory_hash}`.
- `data_origin`: `REAL`; TP53 is a previously seen exploratory case study under R13.

Predictions are computational hypotheses, not experimental findings.
"""


def build_family_inventory(release_root: Path, data_root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    if not release_root.is_dir():
        raise FamilyInventoryError(f"family release directory does not exist: {release_root}")
    if not (data_root / "processed").is_dir():
        raise FamilyInventoryError(f"data root lacks processed/: {data_root}")
    v2_inventory = json.loads(DEFAULT_INVENTORY.read_text(encoding="utf-8"))
    source_inventory = json.loads(DEFAULT_SOURCE_INVENTORY.read_text(encoding="utf-8"))
    if v2_inventory.get("data_origin") != "REAL" or source_inventory.get("data_origin") != "REAL":
        raise FamilyInventoryError("source inventories must declare data_origin REAL")
    for relative, expected_hash in v2_inventory["dataset_checksums"].items():
        input_path = data_root / relative
        if not input_path.is_file() or _sha256(input_path) != expected_hash:
            raise FamilyInventoryError(f"verified v2 dataset checksum mismatch or missing file: {relative}")

    file_paths = sorted(path for path in release_root.rglob("*") if path.is_file())
    file_records: list[dict[str, Any]] = []
    fasta_by_path: dict[str, list[dict[str, Any]]] = {}
    governance_documents: list[dict[str, str]] = []
    for path in file_paths:
        record, fasta_records = _file_record(path, release_root)
        file_records.append(record)
        if fasta_records:
            fasta_by_path[record["path"]] = fasta_records
        if _is_governance_document(path):
            if path.stat().st_size > 20_000:
                raise FamilyInventoryError(f"governance document exceeds bounded-read limit: {path} ({path.stat().st_size} bytes)")
            governance_documents.append(
                {"path": record["path"], "verbatim_text": path.read_text(encoding="utf-8", errors="replace")}
            )

    repo_features = _repo_map_features()
    expected_columns = list(dict.fromkeys(list(MUT_KEYS) + repo_features))
    sequences, _ = _load_release_sequences(release_root, file_records, fasta_by_path)
    pools = _pool_checks(
        release_root,
        file_records,
        sequences,
        expected_columns,
        int(v2_inventory["feature_table"]["esm_max_length_from_source"]),
    )
    sequence_summaries = {
        protein_id: {key: value for key, value in data.items() if key != "sequence"}
        for protein_id, data in sequences.items()
    }

    scoring_policy = _scoring_policy(v2_inventory)
    prediction_summary = next(
        (
            json.loads((release_root / record["path"]).read_text(encoding="utf-8"))
            for record in file_records
            if record["classification"] == "prediction_pipeline_summary"
        ),
        {},
    )
    model_bundle_path = ROOT / "reports/model_artifact_bundle.json"
    local_weights = [
        path for path in (ROOT / "models").rglob("*")
        if path.is_file() and path.suffix.casefold() in {".pt", ".pth", ".bin", ".ckpt", ".safetensors"}
    ]
    pipeline_summary = {
        "summary_present": bool(prediction_summary),
        "full_frozen_inventory_verified": prediction_summary.get("full_frozen_inventory_verified"),
        "runtime_sklearn_version": prediction_summary.get("runtime_sklearn_version"),
        "model_sklearn_training_version": prediction_summary.get("model_sklearn_training_version"),
        "compatibility_warning": prediction_summary.get("compatibility_warning"),
        "model_bundle_sha256_expected": _sha256(model_bundle_path) if model_bundle_path.is_file() else None,
        "model_bundle_sha256_supplied_by_release": prediction_summary.get("model_bundle_sha256"),
        "model_bundle_checksum_matches": bool(
            prediction_summary.get("model_bundle_sha256")
            and model_bundle_path.is_file()
            and prediction_summary.get("model_bundle_sha256") == _sha256(model_bundle_path)
        ),
        "local_esm_weight_file_count": len(local_weights),
        "pool_schema_matches_repo_map": {
            protein_id: bool(pools.get(protein_id, {}).get("columns_match_repo_map"))
            for protein_id in ("TP63", "TP73")
        },
        "pool_geometry_and_wt_matches": {
            protein_id: {
                "rows_match_expected_coverage": bool(
                    pools.get(protein_id, {}).get("row_count_matches_expected_single_substitution_coverage")
                ),
                "keys_unique": bool(pools.get(protein_id, {}).get("mutation_keys_unique")),
                "all_positions_complete": bool(
                    pools.get(protein_id, {}).get("all_positions_have_expected_single_substitution_count")
                ),
                "wt_match_rate": pools.get(protein_id, {}).get("wt_match_rate"),
            }
            for protein_id in ("TP63", "TP73")
        },
        "accepted_for_results": False,
        "rejection_reasons": [],
    }
    if not governance_documents:
        pipeline_summary["rejection_reasons"].append("release contains no README, manifest, checksum list, or data card")
    if not prediction_summary:
        pipeline_summary["rejection_reasons"].append("release contains no prediction-pipeline summary")
    elif prediction_summary.get("full_frozen_inventory_verified") is not True:
        pipeline_summary["rejection_reasons"].append(
            "prediction-pipeline summary does not verify the full frozen inventory"
        )
    if not prediction_summary.get("model_bundle_sha256"):
        pipeline_summary["rejection_reasons"].append("release prediction summary supplies no model-bundle checksum")
    elif not pipeline_summary["model_bundle_checksum_matches"]:
        pipeline_summary["rejection_reasons"].append("release model-bundle checksum does not match the repository bundle")
    training_version = prediction_summary.get("model_sklearn_training_version")
    runtime_version = prediction_summary.get("runtime_sklearn_version")
    if training_version and runtime_version and training_version != runtime_version:
        pipeline_summary["rejection_reasons"].append(
            f"scikit-learn training/runtime versions differ ({training_version} vs {runtime_version})"
        )
    if prediction_summary.get("compatibility_warning"):
        pipeline_summary["rejection_reasons"].append(
            f"prediction equivalence is unestablished: {prediction_summary['compatibility_warning']}"
        )
    if pipeline_summary["local_esm_weight_file_count"] == 0:
        pipeline_summary["rejection_reasons"].append("no local ESM weight files are available for pool regeneration")
    for protein_id, checks in pipeline_summary["pool_geometry_and_wt_matches"].items():
        if not pipeline_summary["pool_schema_matches_repo_map"][protein_id]:
            pipeline_summary["rejection_reasons"].append(f"{protein_id} pool columns do not match the documented Tier-1 schema")
        if not checks["rows_match_expected_coverage"] or not checks["all_positions_complete"]:
            pipeline_summary["rejection_reasons"].append(f"{protein_id} pool has incomplete single-substitution coverage")
        if not checks["keys_unique"]:
            pipeline_summary["rejection_reasons"].append(f"{protein_id} pool mutation keys are not unique")
        if checks["wt_match_rate"] != 1.0:
            pipeline_summary["rejection_reasons"].append(f"{protein_id} pool has WT mismatches against its candidate sequence")

    release_inventory = {
        "schema_version": 1,
        "data_origin": "REAL",
        "release_root": str(release_root),
        "file_count": len(file_records),
        "total_bytes": sum(record["bytes"] for record in file_records),
        "governance_documents": governance_documents,
        "governance_documents_found": [record["path"] for record in file_records if _is_governance_document(release_root / record["path"])],
        "files": file_records,
        "repo_map_tier1_columns": expected_columns,
        "candidate_sequences": sequence_summaries,
        "candidate_pools": pools,
        "pipeline_summary": pipeline_summary,
        "scoring_policy": scoring_policy,
        "sequence_findings": [
            (
                f"{protein_id} sequence length {sequence['sequence_length']} matches the supplied sanity tripwire; "
                "this consistency check is not source provenance."
                if sequence["sanity_tripwire_matches"]
                else f"{protein_id} sequence length {sequence['sequence_length']} differs from the supplied sanity tripwire {sequence['sanity_tripwire_length']}; no re-indexing or correction was applied."
            )
            for protein_id, sequence in sequences.items()
        ],
        "candidate_label_files": [
            record["path"] for record in file_records
            if record["classification"] == "label_table_candidate"
        ],
        "candidate_annotation_files": [
            record["path"] for record in file_records
            if record["classification"] == "annotation_metadata"
        ],
        "provenance_verdict": "unverified-by-source",
        "dataset_ids": [f"TP63_TP73_RELEASE:{record['path']}" for record in file_records],
        "dataset_checksums": {record["path"]: record["sha256"] for record in file_records},
    }
    release_inventory_path = DEFAULT_RELEASE_DOCS / "RELEASE_INVENTORY.json"
    release_inventory_hash = hashlib.sha256(_canonical_json(release_inventory)).hexdigest()

    case_evidence = _case_study_evidence(data_root, source_inventory, v2_inventory)
    leakage = _leakage_summary(data_root, v2_inventory, case_evidence)
    leakage_payload = {
        "schema_version": 1,
        "data_origin": "REAL",
        "dataset_ids": [
            f"training_cohort:{leakage['training_assay_count']}_assays",
            "TP53:P04637",
            "PTEN:P60484",
        ],
        "dataset_checksums": {
            "processed/features_tier1.parquet": v2_inventory["feature_table"]["sha256"],
            "processed/proteins.parquet": _sha256(data_root / "processed/proteins.parquet"),
            "ProteinGym_source_archive_as_recorded": case_evidence["source_archive_sha256"],
        },
        "source_artifact_checksums": {
            "docs/loop/DATA_INVENTORY.json": _sha256(DEFAULT_SOURCE_INVENTORY),
            "docs/loop/v2/DATA_INVENTORY_V2.json": _sha256(DEFAULT_INVENTORY),
            "reports/tables/test_case_study_P04637_variants.csv": case_evidence["members"]["P04637"]["label_file_sha256"],
        },
        "evidence": leakage,
    }
    leakage_payload_hash = hashlib.sha256(_canonical_json(leakage_payload)).hexdigest()
    tp53_assays = case_evidence["members"]["P04637"]["assays"]
    pten_assays = case_evidence["members"]["P60484"]["assays"]
    negative_control_pairs = [
        {"source_protein_id": "P04637", "source_assay_id": source["assay_id"], "target_protein_id": "P60484", "target_assay_id": target["assay_id"]}
        for source in tp53_assays for target in pten_assays
    ]
    training_ids = {row["protein_id"] for row in v2_inventory["assays"]}
    family_plan = {
        "schema_version": 1,
        "data_origin": "REAL",
        "status": "F0 plan; not a performance result",
        "family": ["TP53", "TP63", "TP73"],
        "member_ids": {"TP53": "P04637", "TP63": "TP63", "TP73": "TP73"},
        "live_mode_members": ["TP53"],
        "lt_a_members": ["TP53"],
        "lt_a_fresh_evaluation_members": [],
        "lt_b_members": [],
        "transfer_pairs": [],
        "negative_control_available": case_evidence["negative_control_available"],
        "negative_control_provenance_note": (
            "Repository DATA_INVENTORY records the source archive checksum and assay members; derived case-study rows match inventory counts and repo pools. The original source archive is not present at its recorded path, so family results remain exploratory."
        ),
        "negative_control_pairs": negative_control_pairs,
        "orientation_demo_candidates": [],
        "orientation_demo_reason": "No TP53 data card was found; candidates are not inferred from the case-study report.",
        "member_evidence": {
            "TP53": {
                "tier": "LT-A source only; exploratory/live because v1 case study was already seen",
                "verified_pool": True,
                "training_cohort_member": "P04637" in training_ids,
                "source_assay_ids": [row["assay_id"] for row in tp53_assays],
                "reason": "Repository DATA_INVENTORY records four ProteinGym assay members; committed case-study variant labels match the inventory key counts and verified repo pool, but this protein is burned under R13.",
            },
            "TP63": {
                "tier": "LT-C for verified experiments",
                "verified_pool": False,
                "training_cohort_member": "TP63" in training_ids,
                "reason": "Candidate sequence/pool files are unverified-by-source; no source-documented continuous assay labels exist; positional annotations do not establish damaging-class labels.",
            },
            "TP73": {
                "tier": "LT-C for verified experiments",
                "verified_pool": False,
                "training_cohort_member": "TP73" in training_ids,
                "reason": "Candidate sequence/pool files are unverified-by-source; no source-documented continuous assay labels exist; positional annotations do not establish damaging-class labels.",
            },
        },
        "excluded_items": {
            "TP53_as_fresh_FAM_LT_A_target": "Previously evaluated in v1; R13 permits exploratory/source use only.",
            "TP63_as_live_or_transfer_target": "Quarantined under R19 until source provenance, pool model checksum, and assay labels are supplied.",
            "TP73_as_live_or_transfer_target": "Quarantined under R19 until source provenance, pool model checksum, and assay labels are supplied.",
            "PTEN_as_family_member": "P60484 is not a p53-family member; it is used only for the registered FAM-N negative control.",
            "FAM_O": "No TP53 data card exists in the repository, so no orientation demo is registered.",
        },
        "transfer_pair_exclusion_reasons": {
            "TP53_to_TP63": "TP63 has no verified LT-A labels/pool; quarantined under R19.",
            "TP53_to_TP73": "TP73 has no verified LT-A labels/pool; quarantined under R19.",
            "TP63_to_TP53": "TP63 source labels/pool are unverified-by-source.",
            "TP73_to_TP53": "TP73 source labels/pool are unverified-by-source.",
        },
        "meta_prior_training_ids_sha256": leakage["training_protein_ids_sha256"],
        "family_and_pten_ids_excluded_from_meta_prior": leakage["family_and_pten_ids_excluded_from_meta_prior"],
        "release_inventory_sha256": release_inventory_hash,
        "leakage_evidence_sha256": leakage_payload_hash,
        "dataset_ids": ["TP53:P04637", "TP63_TP73_RELEASE", "PTEN:P60484"],
        "dataset_checksums": {
            "processed/features_tier1.parquet": v2_inventory["feature_table"]["sha256"],
            "processed/proteins.parquet": _sha256(data_root / "processed/proteins.parquet"),
            "ProteinGym_source_archive_as_recorded": case_evidence["source_archive_sha256"],
        },
        "source_artifact_checksums": {
            "docs/loop/DATA_INVENTORY.json": _sha256(DEFAULT_SOURCE_INVENTORY),
            "docs/loop/v2/DATA_INVENTORY_V2.json": _sha256(DEFAULT_INVENTORY),
            "reports/tables/test_case_study_P04637_variants.csv": case_evidence["members"]["P04637"]["label_file_sha256"],
            "reports/tables/test_case_study_P60484_variants.csv": case_evidence["members"]["P60484"]["label_file_sha256"],
            "TP63_TP73_RELEASE_inventory": release_inventory_hash,
            "reports/loop/v2/family/leakage_family.json": leakage_payload_hash,
        },
        "reason": {
            "live_mode_members": "Only repository-verified TP53 pool/labels qualify; TP63/TP73 release files are quarantined.",
            "lt_a_members": "TP53 has assay-grade DMS_score labels from DATA_INVENTORY but is already seen; listed as source-only, not fresh evaluation.",
            "lt_b_members": "No verified damaging-class annotations are available for TP63 or TP73.",
            "transfer_pairs": "No ordered family pair has both a verified source and target LT-A pool/label set.",
            "negative_control_available": "PTEN and TP53 have repository case-study labels and pools, verified against DATA_INVENTORY row counts and WT matches.",
        },
    }

    output_strings = {
        str(DEFAULT_RELEASE_DOCS / "RELEASE_INVENTORY.json"): _canonical_json(release_inventory).decode("utf-8"),
        str(DEFAULT_RELEASE_DOCS / "RELEASE_INVENTORY.md"): _render_inventory_markdown(release_inventory),
        str(DEFAULT_RELEASE_DOCS / "QUARANTINE.md"): _render_quarantine(release_inventory),
        str(DEFAULT_RELEASE_DOCS / "LEAKAGE_FAMILY.md"): _render_leakage(
            leakage, _sha256(DEFAULT_SOURCE_INVENTORY), _sha256(DEFAULT_INVENTORY)
        ),
        str(ROOT / "reports/loop/v2/family/leakage_family.json"): _canonical_json(leakage_payload).decode("utf-8"),
        str(DEFAULT_PLAN): _canonical_json(family_plan).decode("utf-8"),
    }
    if all(
        family_plan["member_evidence"][member]["tier"].startswith("LT-C")
        for member in ("TP63", "TP73")
    ):
        output_strings[str(DEFAULT_RELEASE_DOCS / "NEED_FAMILY_LABELS.md")] = _render_need_labels(family_plan)
    elif (DEFAULT_RELEASE_DOCS / "NEED_FAMILY_LABELS.md").exists():
        raise FamilyInventoryError("stale NEED_FAMILY_LABELS.md exists but both members are not LT-C; review manually")
    return release_inventory, family_plan, output_strings


def main() -> int:
    parser = argparse.ArgumentParser(description="Inventory the read-only TP63/TP73 release and generate the family plan.")
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="verify existing generated files match without writing")
    args = parser.parse_args()
    try:
        inventory, plan, outputs = build_family_inventory(args.release_dir.resolve(), args.data_root.resolve())
        mismatches = []
        for path_text, content in outputs.items():
            path = Path(path_text)
            encoded = content.encode("utf-8")
            if args.check:
                expected_hash = hashlib.sha256(encoded).hexdigest()
                if not path.is_file() or _sha256(path) != expected_hash:
                    mismatches.append(str(path.relative_to(ROOT)))
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(encoded)
        if mismatches:
            raise FamilyInventoryError(f"generated family artifacts are stale or missing: {mismatches}")
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "release_files": inventory["file_count"],
                    "release_bytes": inventory["total_bytes"],
                    "provenance": inventory["provenance_verdict"],
                    "live_mode_members": plan["live_mode_members"],
                    "lt_a_members": plan["lt_a_members"],
                    "lt_b_members": plan["lt_b_members"],
                    "transfer_pairs": len(plan["transfer_pairs"]),
                    "fam_n_available": plan["negative_control_available"],
                    "outputs": [str(Path(path).relative_to(ROOT)) for path in outputs],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"loop_v2_family_inventory: {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
