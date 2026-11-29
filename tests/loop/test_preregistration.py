from __future__ import annotations

import hashlib
import json
from pathlib import Path

from xynapse.loop.config import load_config
from scripts.run_loop_benchmark import _prereg_assignments

ROOT = Path(__file__).resolve().parents[2]
INVENTORY_PATH = ROOT / "docs/loop/DATA_INVENTORY.json"
PREREG_PATH = ROOT / "docs/loop/PREREG.md"


def _inventory() -> dict:
    return json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))


def test_benchmark_split_is_deterministic_and_matches_recorded_test_assays() -> None:
    config = load_config()
    inventory = _inventory()
    benchmark = config["proteins"]["benchmark"]
    recorded = inventory["heldout_feature_label_intersections"]
    expected = {
        (row["protein_id"], row["target"], row["assay_id"])
        for row in recorded
    }
    actual = {
        (row["protein_id"], row["target"], row["assay_id"])
        for row in benchmark
    }
    assert actual == expected

    for target in sorted({row["target"] for row in benchmark}):
        target_rows = sorted(
            (row for row in benchmark if row["target"] == target),
            key=lambda row: hashlib.sha256(row["protein_id"].encode("utf-8")).hexdigest(),
        )
        dev_count = len(target_rows) // 2
        for index, row in enumerate(target_rows):
            assert row["split"] == ("dev" if index < dev_count else "test")


def test_case_studies_are_explicitly_demo_only() -> None:
    config = load_config()
    inventory = _inventory()
    expected = {
        (row["protein_id"], row["target"], row["assay_id"])
        for row in inventory["protein_gym_case_study_assays"]
    }
    actual_rows = config["proteins"]["case_studies"]
    actual = {
        (row["protein_id"], row["target"], row["assay_id"])
        for row in actual_rows
    }
    assert actual == expected
    assert all(row["split"] == "demo_only" for row in actual_rows)
    assert not {
        (row["protein_id"], row["target"])
        for row in config["proteins"]["benchmark"]
    } & {
        (row["protein_id"], row["target"])
        for row in actual_rows
    }


def test_frozen_model_cohorts_have_no_protein_or_cluster_leakage() -> None:
    config = load_config()
    inventory = _inventory()
    by_target_and_protein = {
        (row["target"], row["protein_id"]): row
        for row in inventory["heldout_feature_label_intersections"]
    }
    for target, cohort in inventory["frozen_cohorts"].items():
        metadata_path = ROOT / cohort["model_metadata_path"]
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["n_proteins"] == cohort["model_metadata_n_proteins"]
        assert len(cohort["training_protein_ids"]) == metadata["n_proteins"]
        assert cohort["label_table_sha256"] == inventory["processed_files"][cohort["label_table"]]["sha256"]
        target_benchmark = [row for row in config["proteins"]["benchmark"] if row["target"] == target]
        training_proteins = set(cohort["training_protein_ids"])
        training_clusters = set(cohort["training_cluster_ids"])
        assert not ({row["protein_id"] for row in target_benchmark} & training_proteins)
        heldout_proteins = set(cohort["heldout_protein_ids"])
        heldout_clusters = set(cohort["heldout_cluster_ids"])
        assert not (heldout_proteins & training_proteins)
        assert not (heldout_clusters & training_clusters)
        assert heldout_proteins == {
            row["protein_id"] for row in inventory["heldout_feature_label_intersections"]
            if row["target"] == target
        }
        assert all(
            set(by_target_and_protein[(target, row["protein_id"])]["cluster_ids"]).isdisjoint(training_clusters)
            for row in target_benchmark
        )


def test_preregistration_machine_block_matches_frozen_config() -> None:
    config = load_config()
    prereg = _prereg_assignments(PREREG_PATH.read_text(encoding="utf-8"), str(PREREG_PATH))
    configured = config["proteins"]["benchmark"]
    key = lambda row: (
        row["protein_id"], row["target"], row["assay_id"], row["split"], row["objective"]
    )
    assert sorted(map(key, prereg)) == sorted(map(key, configured))
