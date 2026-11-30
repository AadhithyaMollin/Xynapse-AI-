from __future__ import annotations

import hashlib
import json
from pathlib import Path

from xynapse.loop.columns import FEATURE_REQUIRED_COLUMNS
from scripts.loop_v2_family_inventory import (
    DEFAULT_INVENTORY,
    _fasta_records,
    _scoring_policy,
    classify_schema,
)


def test_release_table_classification_uses_schema_not_filename() -> None:
    assert classify_schema(list(FEATURE_REQUIRED_COLUMNS), ".parquet") == "tier1_pool_candidate"
    assert classify_schema(
        ["protein_id", "position", "wt", "mut", "DMS_score"], ".parquet"
    ) == "label_table_candidate"
    assert classify_schema(
        ["protein_id", "position", "wt", "mut", "ddg_pred"], ".parquet"
    ) == "prediction_table_candidate"
    assert classify_schema(
        ["protein_id", "position", "annotation_type", "annotation"], ".parquet"
    ) == "annotation_metadata"
    assert classify_schema(["protein_id", "position", "wt", "mut"], ".parquet") == "mutation_key_table"


def test_fasta_inventory_records_sequence_identity_without_exporting_sequence(tmp_path: Path) -> None:
    path = tmp_path / "fixture.fasta"
    path.write_text(">Q9TEST|fixture organism\nACD\nEF\n", encoding="utf-8")
    records = _fasta_records(path)
    assert len(records) == 1
    assert records[0]["accession_token"] == "Q9TEST"
    assert records[0]["sequence_length_without_gaps"] == 5
    assert records[0]["canonical_without_gaps"] is True
    assert records[0]["sequence_sha256_without_gaps"] == hashlib.sha256(b"ACDEF").hexdigest()
    assert records[0]["sequence"] == "ACDEF"


def test_release_classification_does_not_promote_predictions_to_labels() -> None:
    columns = ["protein_id", "position", "wt", "mut", "ddg_pred", "p_impact"]
    assert classify_schema(columns, ".parquet") == "prediction_table_candidate"
    assert classify_schema(
        ["protein_id", "position", "wt", "mut", "annotation_type", "annotation"], ".parquet"
    ) == "annotation_metadata"


def test_scoring_context_policy_matches_verified_source_checksum() -> None:
    inventory = json.loads(DEFAULT_INVENTORY.read_text(encoding="utf-8"))
    policy = _scoring_policy(inventory)
    assert policy["verified_against_v1_inventory"] is True
    assert policy["source_sha256"] == inventory["source_artifact_checksums"]["src/xynapse/esm_scoring.py"]
    assert policy["max_residue_length"] == inventory["feature_table"]["esm_max_length_from_source"]
    assert policy["training_pool_positions_truncated_by_context_limit"] is False
