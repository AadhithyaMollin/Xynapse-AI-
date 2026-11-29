from __future__ import annotations

import json
from pathlib import Path
import re

import pandas as pd
import pytest

from xynapse.loop.io import CandidateLoadError, load_candidates
from scripts.run_loop_benchmark import RealBenchmarkError, run_benchmark
from .test_io import _write_pool

ROOT = Path(__file__).resolve().parents[2]


def _inventory_checksums() -> set[str]:
    inventory = json.loads((ROOT / "docs/loop/DATA_INVENTORY.json").read_text(encoding="utf-8"))
    checksums = {
        entry["sha256"]
        for entry in inventory["processed_files"].values()
    }
    checksums.update(entry["sha256"] for entry in inventory["source_files"].values())
    checksums.add(inventory["model_bundle"]["manifest_sha256"])
    checksums.add(inventory["model_bundle"]["archive_sha256"])
    checksums.update(
        entry["sha256"]
        for entry in inventory["model_bundle"]["frozen_inference_files"].values()
    )
    checksums.update(assay["sha256"] for assay in inventory["protein_gym_case_study_assays"])
    for pool in inventory.get("pipeline_generated_pools", []):
        checksums.update(
            pool[field]
            for field in (
                "predictions_sha256",
                "features_sha256",
                "model_artifact_manifest_sha256",
                "model_bundle_archive_sha256",
                "source_features_sha256",
            )
            if isinstance(pool.get(field), str)
        )
    return checksums


def test_product_sources_never_import_from_tests() -> None:
    roots = (ROOT / "src", ROOT / "app", ROOT / "scripts")
    forbidden = re.compile(r"^\s*(?:from\s+tests(?:\.|\s)|import\s+tests(?:\.|\s))", re.MULTILINE)
    offenders = []
    for source_root in roots:
        for path in source_root.rglob("*.py"):
            if forbidden.search(path.read_text(encoding="utf-8")):
                offenders.append(path.relative_to(ROOT).as_posix())
    assert not offenders, f"product code must not import test fixtures: {sorted(offenders)}"


def test_benchmark_entry_point_is_real_only_and_preregistration_gated() -> None:
    runner = (ROOT / "scripts/run_loop_benchmark.py").read_text(encoding="utf-8")
    assert 'parser.add_argument("--data",' not in runner
    assert "synthetic" not in runner.lower()
    assert "--prereg-commit" in runner
    assert "data_origin=\"REAL\"" in runner


def test_case_study_assays_are_blocked_from_dev_test_benchmark() -> None:
    from argparse import Namespace

    args = Namespace(
        inventory=ROOT / "docs/loop/DATA_INVENTORY.json",
        protein="P60484",
        target="stability",
        assay_id="PTEN_HUMAN_Matreyek_2021",
    )
    with pytest.raises(RealBenchmarkError, match="demo-only"):
        run_benchmark(args)


def test_reports_and_readme_have_real_provenance_only() -> None:
    report_root = ROOT / "reports/loop"
    known_checksums = _inventory_checksums()
    if report_root.exists():
        for path in sorted(report_root.rglob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            assert payload.get("data_origin") == "REAL", f"{path}: data_origin must be REAL"
            dataset_ids = payload.get("dataset_ids")
            dataset_checksums = payload.get("dataset_checksums")
            assert isinstance(dataset_ids, list) and dataset_ids, f"{path}: missing dataset_ids"
            assert isinstance(dataset_checksums, dict) and dataset_checksums, f"{path}: missing dataset_checksums"
            assert set(dataset_checksums.values()) <= known_checksums, f"{path}: unknown dataset checksum"
        for path in report_root.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".png", ".svg", ".pdf"}:
                assert "synthetic" not in path.name.lower(), f"synthetic figure filename is forbidden: {path}"

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    begin = "<!-- LOOP:BEGIN -->"
    end = "<!-- LOOP:END -->"
    if begin in readme or end in readme:
        assert readme.count(begin) == 1 and readme.count(end) == 1
        block = readme.split(begin, 1)[1].split(end, 1)[0]
        assert "synthetic" not in block.lower(), "README Lab Loop block must not mention synthetic results"


def test_pool_without_provenance_is_rejected(tmp_path: Path) -> None:
    directory, _ = _write_pool(tmp_path / "pool")
    with pytest.raises(CandidateLoadError, match="missing provenance record"):
        load_candidates(
            directory,
            "PTEST",
            "stability",
            provenance_path=directory / "missing_pipeline_summary.json",
        )


def test_pool_modified_after_provenance_hash_is_rejected(tmp_path: Path) -> None:
    directory, _ = _write_pool(tmp_path / "pool")
    prediction_path = directory / "predictions.parquet"
    predictions = pd.read_parquet(prediction_path)
    predictions.loc[0, "ddg_pred"] += 0.5
    predictions.to_parquet(prediction_path, index=False)
    with pytest.raises(CandidateLoadError, match="provenance predictions_sha256 mismatch"):
        load_candidates(directory, "PTEST", "stability")
