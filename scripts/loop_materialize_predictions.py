#!/usr/bin/env python3
"""Materialize held-out scores from cached real Tier-1 features and the frozen model bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xynapse.freeze import verify_frozen
from xynapse.prediction import load_prediction_context, predict_mutations
from xynapse.loop.config import load_config
from xynapse.loop.io import CandidateLoadError, load_candidates


class MaterializationError(ValueError):
    """Frozen model materialization inputs are incomplete or fail verification."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as exc:
        raise MaterializationError(f"{path}: cannot hash file: {exc}") from exc
    return digest.hexdigest()


def _runtime_versions() -> dict[str, str]:
    packages = {
        "numpy": "numpy",
        "pandas": "pandas",
        "scikit-learn": "scikit-learn",
        "lightgbm": "lightgbm",
    }
    try:
        return {name: version(distribution) for name, distribution in packages.items()}
    except PackageNotFoundError as exc:
        raise MaterializationError(f"inference runtime package is missing: {exc}") from exc


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MaterializationError(f"{path}: cannot read JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise MaterializationError(f"{path}: expected a JSON object")
    return value


def _inventory_data_path(raw_path: str, inventory: dict[str, Any], data_root: Path) -> Path:
    source_root = Path(str(inventory["data_root"])).expanduser().resolve()
    source = Path(raw_path).expanduser()
    if source.is_absolute():
        try:
            return data_root / source.relative_to(source_root)
        except ValueError as exc:
            raise MaterializationError(f"inventory path {source} is outside recorded data_root {source_root}") from exc
    return data_root / source


def _data_root(inventory: dict[str, Any], override: str | None) -> Path:
    raw = override or os.environ.get("XYNAPSE_DATA_ROOT") or inventory.get("data_root")
    if not isinstance(raw, str) or not raw.strip():
        raise MaterializationError("real data root is missing; pass --data-root or set XYNAPSE_DATA_ROOT")
    path = Path(raw).expanduser().resolve()
    if not path.is_dir():
        raise MaterializationError(f"{path}: real data root does not exist or is not a directory")
    return path


def _verify_frozen_bundle(inventory: dict[str, Any], temp_dir: Path) -> Path:
    manifest_path = ROOT / "reports/model_artifact_bundle.json"
    bundle_record = inventory.get("model_bundle")
    if not isinstance(bundle_record, dict):
        raise MaterializationError("DATA_INVENTORY.json is missing model_bundle")
    expected_manifest_hash = bundle_record.get("manifest_sha256")
    if not isinstance(expected_manifest_hash, str) or _sha256(manifest_path) != expected_manifest_hash:
        raise MaterializationError(f"{manifest_path}: checksum does not match DATA_INVENTORY.json model_bundle")
    manifest = _read_json(manifest_path)
    archive_name = manifest.get("archive")
    archive_sha = manifest.get("archive_sha256")
    prefix = manifest.get("esm_model_short")
    files = manifest.get("files")
    if not isinstance(archive_name, str) or not isinstance(archive_sha, str) or not isinstance(prefix, str):
        raise MaterializationError(f"{manifest_path}: frozen archive provenance fields are missing")
    if not isinstance(files, dict):
        raise MaterializationError(f"{manifest_path}: frozen model file inventory is missing")
    if bundle_record.get("archive_sha256") != archive_sha:
        raise MaterializationError(f"{manifest_path}: archive SHA differs from DATA_INVENTORY.json")
    archive_path = ROOT / "models" / "esm2_t12_35M_handoff" / archive_name
    if _sha256(archive_path) != archive_sha:
        raise MaterializationError(f"{archive_path}: frozen model bundle archive checksum mismatch")
    bundle_dir = temp_dir / prefix
    bundle_dir.mkdir(parents=True, exist_ok=False)
    frozen_names = sorted(name for name, record in files.items() if isinstance(record, dict) and record.get("frozen") is True)
    if not frozen_names:
        raise MaterializationError(f"{manifest_path}: no frozen model files are listed")
    try:
        with zipfile.ZipFile(archive_path) as archive:
            for name in frozen_names:
                archive_member = f"{prefix}/{name}"
                try:
                    payload = archive.read(archive_member)
                except (KeyError, zipfile.BadZipFile) as exc:
                    raise MaterializationError(f"{archive_path}: missing frozen archive member {archive_member!r}") from exc
                expected = files[name].get("sha256")
                observed = hashlib.sha256(payload).hexdigest()
                if not isinstance(expected, str) or observed != expected:
                    raise MaterializationError(
                        f"{archive_path}:{archive_member}: checksum mismatch; expected {expected}, observed {observed}"
                    )
                (bundle_dir / name).write_bytes(payload)
    except zipfile.BadZipFile as exc:
        raise MaterializationError(f"{archive_path}: invalid frozen model archive: {exc}") from exc
    frozen_path = bundle_dir / "FROZEN.json"
    if not frozen_path.is_file():
        raise MaterializationError(f"{archive_path}: frozen model bundle lacks FROZEN.json")
    valid, problems = verify_frozen(frozen_path, bundle_dir)
    if not valid:
        raise MaterializationError(f"{bundle_dir}: frozen model integrity check failed: {problems}")
    return bundle_dir


def _expected_pool_records(config: dict[str, Any], inventory: dict[str, Any]) -> list[dict[str, Any]]:
    recorded = {
        (row.get("protein_id"), row.get("target")): row
        for row in inventory.get("heldout_feature_label_intersections", [])
        if isinstance(row, dict)
    }
    result: list[dict[str, Any]] = []
    for assignment in config["proteins"]["benchmark"]:
        identity = (assignment["protein_id"], assignment["target"])
        record = recorded.get(identity)
        if record is None:
            raise MaterializationError(f"{identity}: missing verified held-out feature/label inventory entry")
        if (
            not record.get("assay_id")
            or record.get("assay_id") != assignment["assay_id"]
            or record.get("split_id") != "test"
        ):
            raise MaterializationError(
                f"{identity}: inventory assay_id or held-out split metadata differs from frozen config"
            )
        result.append({**assignment, "inventory_record": record})
    return result


def materialize(
    *, inventory_path: Path, data_root_override: str | None = None, output_root: Path | None = None
) -> list[dict[str, Any]]:
    inventory = _read_json(inventory_path)
    if inventory.get("data_origin") != "REAL":
        raise MaterializationError(f"{inventory_path}: data_origin must be REAL")
    config = load_config()
    data_root = _data_root(inventory, data_root_override)
    processed = inventory.get("processed_files", {})
    feature_entry = processed.get("features_tier1.parquet") if isinstance(processed, dict) else None
    if not isinstance(feature_entry, dict) or not isinstance(feature_entry.get("path"), str):
        raise MaterializationError("DATA_INVENTORY.json is missing processed_files.features_tier1.parquet.path")
    expected_feature_hash = feature_entry.get("sha256")
    if not isinstance(expected_feature_hash, str):
        raise MaterializationError("DATA_INVENTORY.json is missing processed_files.features_tier1.parquet.sha256")
    features_path = _inventory_data_path(feature_entry["path"], inventory, data_root)
    observed_feature_hash = _sha256(features_path)
    if observed_feature_hash != expected_feature_hash:
        raise MaterializationError(
            f"{features_path}: Tier-1 feature checksum mismatch; expected {expected_feature_hash}, "
            f"observed {observed_feature_hash}"
        )
    records = _expected_pool_records(config, inventory)
    existing = inventory.get("pipeline_generated_pools", [])
    if not isinstance(existing, list):
        raise MaterializationError("DATA_INVENTORY.json field pipeline_generated_pools must be a list")
    requested_proteins = {record["protein_id"] for record in records}
    if any(
        isinstance(row, dict) and row.get("protein_id") in requested_proteins
        for row in existing
    ):
        raise MaterializationError("DATA_INVENTORY.json already records a generated pool for one of these proteins")
    if not isinstance(inventory.get("model_bundle"), dict):
        raise MaterializationError("DATA_INVENTORY.json is missing model_bundle")
    if output_root is None:
        output_root = data_root / "processed" / "lab_loop_pools"
    output_root = output_root.expanduser().resolve()
    if output_root.exists():
        raise MaterializationError(
            f"{output_root}: refusing to overwrite existing output; choose a new --out directory"
        )
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix="lab-loop-pools-", dir=output_root.parent))
    published = False
    materialized: list[dict[str, Any]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="xynapse-frozen-model-") as model_temp:
            model_dir = _verify_frozen_bundle(inventory, Path(model_temp))
            context = load_prediction_context(
                model_dir,
                ROOT / "configs/config.yaml",
                features_path,
            )
            all_features = pd.read_parquet(features_path)
            expected_metadata = _read_json(ROOT / "models/esm2_t12_35M/FROZEN.json")
            inference_runtime = _runtime_versions()
            model_runtime = {
                target: _read_json(ROOT / "models/esm2_t12_35M" / f"{target}_tier1.json")["library_versions"]
                for target in ("function", "stability")
            }
            if context["frozen"] != expected_metadata:
                raise MaterializationError("loaded frozen bundle metadata differs from the checked-in frozen metadata")
            safe_ids: set[str] = set()
            for assignment in records:
                protein_id = assignment["protein_id"]
                target = assignment["target"]
                inventory_record = assignment["inventory_record"]
                protein_features = all_features.loc[
                    all_features["protein_id"].astype("string").eq(protein_id)
                ].copy()
                if len(protein_features) != inventory_record["feature_rows"]:
                    raise MaterializationError(
                        f"{features_path}: {protein_id} feature-row count differs from DATA_INVENTORY.json"
                    )
                positions = sorted(protein_features["position"].unique().tolist())
                if not positions or positions != list(range(1, int(max(positions)) + 1)):
                    raise MaterializationError(f"{features_path}: {protein_id} positions are not contiguous from one")
                if len(protein_features) != 19 * len(positions):
                    raise MaterializationError(
                        f"{features_path}: {protein_id} expected 19 substitutions per position, "
                        f"found {len(protein_features)} rows across {len(positions)} positions"
                    )
                name = re.sub(r"[^A-Za-z0-9._-]", "_", protein_id)
                if name in safe_ids:
                    raise MaterializationError(f"protein IDs collide after output-path normalization: {name!r}")
                safe_ids.add(name)
                protein_dir = staging_root / name
                protein_dir.mkdir(parents=True, exist_ok=False)
                protein_length = int(max(positions))
                predictions = predict_mutations(
                    protein_features,
                    context,
                    protein_length=protein_length,
                )
                predictions_path = protein_dir / "predictions.parquet"
                subset_features_path = protein_dir / "features_tier1.parquet"
                predictions.to_parquet(predictions_path, index=False)
                protein_features.to_parquet(subset_features_path, index=False)
                prediction_hash = _sha256(predictions_path)
                subset_feature_hash = _sha256(subset_features_path)
                model_manifest_hash = _sha256(ROOT / "reports/model_artifact_bundle.json")
                summary = {
                    "data_origin": "REAL",
                    "protein_id": protein_id,
                    "target": target,
                    "sequence_length_from_verified_feature_positions": protein_length,
                    "prediction_rows": len(predictions),
                    "predictions_sha256": prediction_hash,
                    "features_sha256": subset_feature_hash,
                    "model_artifact_manifest_sha256": model_manifest_hash,
                    "model_bundle_archive_sha256": inventory["model_bundle"]["archive_sha256"],
                    "source_features_sha256": expected_feature_hash,
                    "inference_runtime": inference_runtime,
                    "model_metadata_library_versions": model_runtime,
                }
                summary_path = protein_dir / "pipeline_summary.json"
                summary_path.write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                try:
                    load_candidates(protein_dir, protein_id, target, provenance_path=summary_path)
                except CandidateLoadError as exc:
                    raise MaterializationError(f"{protein_dir}: generated pool failed loader validation: {exc}") from exc
                published_record = {
                    "protein_id": protein_id,
                    "target": target,
                    "assay_id": assignment["assay_id"],
                    "split": assignment["split"],
                    "output_path": str(output_root / name),
                    "predictions_path": str(output_root / name / "predictions.parquet"),
                    "features_path": str(output_root / name / "features_tier1.parquet"),
                    "provenance_path": str(output_root / name / "pipeline_summary.json"),
                    "predictions_sha256": prediction_hash,
                    "features_sha256": subset_feature_hash,
                    "model_artifact_manifest_sha256": model_manifest_hash,
                    "model_bundle_archive_sha256": inventory["model_bundle"]["archive_sha256"],
                    "source_features_sha256": expected_feature_hash,
                    "inference_runtime": inference_runtime,
                    "model_metadata_library_versions": model_runtime,
                    "prediction_rows": len(predictions),
                    "rows": len(predictions),
                    "source": "pipeline-generated with frozen Tier-1 models from verified Tier-1 features",
                }
                materialized.append(published_record)
        os.replace(staging_root, output_root)
        published = True
    finally:
        if not published and staging_root.exists():
            shutil.rmtree(staging_root)
    inventory["pipeline_generated_pools"] = sorted(
        [*existing, *materialized], key=lambda row: (row["target"], row["protein_id"])
    )
    temporary_inventory = inventory_path.with_suffix(inventory_path.suffix + ".tmp")
    temporary_inventory.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary_inventory.replace(inventory_path)
    return materialized


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=ROOT / "docs/loop/DATA_INVENTORY.json")
    parser.add_argument("--data-root", help="real-data root; defaults to XYNAPSE_DATA_ROOT or verified inventory")
    parser.add_argument("--out", type=Path, help="new output directory; defaults below real processed data")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        records = materialize(
            inventory_path=args.inventory.resolve(),
            data_root_override=args.data_root,
            output_root=args.out,
        )
    except (MaterializationError, OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "data_origin": "REAL",
        "generated_pool_count": len(records),
        "inventory": str(args.inventory.resolve()),
        "output_root": str(args.out.resolve()) if args.out else str(Path(records[0]["output_path"]).parent),
        "protein_ids": [row["protein_id"] for row in records],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
