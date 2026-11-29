#!/usr/bin/env python3
"""Verify Lab Loop claims and figures are reproducible from committed REAL JSON."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import make_loop_report as report


class ClaimsAuditError(ValueError):
    """A generated claim is stale, untraceable, or lacks real provenance."""


def _numeric_values(value: Any) -> Iterable[float | int]:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        if math.isfinite(float(value)):
            yield value
        return
    if isinstance(value, dict):
        for key in sorted(value):
            yield from _numeric_values(value[key])
        return
    if isinstance(value, list):
        for item in value:
            yield from _numeric_values(item)


def _source_number_tokens(payloads: Iterable[dict[str, Any]]) -> set[str]:
    payload_list = list(payloads)
    allowed: set[str] = set()

    def add_number(number: int | float) -> None:
        allowed.add(f"{float(number):.3f}")
        allowed.add(f"{float(number) * 100:.3f}")
        if isinstance(number, int) and not isinstance(number, bool):
            allowed.add(str(number))

    for payload in payload_list:
        for number in _numeric_values(payload):
            add_number(number)

    episodes = [
        payload for payload in payload_list
        if isinstance(payload.get("assay_id"), str)
        and isinstance(payload.get("metrics"), dict)
        and isinstance(payload.get("rounds"), list)
    ]
    for target in ("function", "stability"):
        for row in report._secondary_rows(episodes, target):
            for field, number in row.items():
                if field != "strategy" and isinstance(number, (int, float)) and not isinstance(number, bool):
                    add_number(number)
    return allowed


def _numeric_tokens(text: str) -> list[str]:
    without_code = re.sub(r"`[^`]*`", "", text)
    without_structural_labels = re.sub(r"SHA-256|ESM-2|Tier-1", "", without_code)
    pattern = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?![A-Za-z0-9_])")
    return [match.group(0) for match in pattern.finditer(without_structural_labels)]


def audit_numeric_literals(texts: Iterable[str], payloads: Iterable[dict[str, Any]]) -> None:
    allowed = _source_number_tokens(payloads)
    for text in texts:
        for token in _numeric_tokens(text):
            try:
                normalized = f"{float(token):.3f}"
            except ValueError as exc:
                raise ClaimsAuditError(f"cannot parse rendered numeric literal {token!r}") from exc
            if normalized not in allowed and token not in allowed:
                raise ClaimsAuditError(f"rendered numeric literal {token!r} has no matching JSON value")


def _inventory_checksums(root: Path) -> set[str]:
    path = root / "docs/loop/DATA_INVENTORY.json"
    try:
        inventory = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ClaimsAuditError(f"{path}: cannot read verified data inventory: {exc}") from exc
    checksums = {
        entry["sha256"]
        for entry in inventory.get("processed_files", {}).values()
        if isinstance(entry, dict) and isinstance(entry.get("sha256"), str)
    }
    checksums.update(
        entry["sha256"]
        for entry in inventory.get("source_files", {}).values()
        if isinstance(entry, dict) and isinstance(entry.get("sha256"), str)
    )
    model_bundle = inventory.get("model_bundle", {})
    for field in ("manifest_sha256", "archive_sha256"):
        if isinstance(model_bundle.get(field), str):
            checksums.add(model_bundle[field])
    checksums.update(
        entry["sha256"]
        for entry in model_bundle.get("frozen_inference_files", {}).values()
        if isinstance(entry, dict) and isinstance(entry.get("sha256"), str)
    )
    checksums.update(
        assay["sha256"]
        for assay in inventory.get("protein_gym_case_study_assays", [])
        if isinstance(assay, dict) and isinstance(assay.get("sha256"), str)
    )
    for pool in inventory.get("pipeline_generated_pools", []):
        if not isinstance(pool, dict):
            continue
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


def _audit_report_artifacts(root: Path, aggregate: dict[str, Any]) -> None:
    report_root = root / "reports/loop"
    inventory_checksums = _inventory_checksums(root)
    for path in sorted(report_root.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ClaimsAuditError(f"{path}: invalid JSON artifact: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("data_origin") != "REAL":
            raise ClaimsAuditError(f"{path}: reports may contain only explicitly REAL provenance")
        ids = payload.get("dataset_ids")
        checksums = payload.get("dataset_checksums")
        if not isinstance(ids, list) or not ids or not isinstance(checksums, dict) or not checksums:
            raise ClaimsAuditError(f"{path}: missing dataset_ids or dataset_checksums")
        unknown = sorted(set(checksums.values()) - inventory_checksums)
        if unknown:
            raise ClaimsAuditError(f"{path}: checksums absent from DATA_INVENTORY.json: {unknown}")

    figure_manifest_path = report_root / "figure_sources.json"
    try:
        manifest = json.loads(figure_manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ClaimsAuditError(f"{figure_manifest_path}: cannot read figure provenance: {exc}") from exc
    if manifest.get("data_origin") != "REAL":
        raise ClaimsAuditError(f"{figure_manifest_path}: figures must declare REAL provenance")
    if manifest.get("dataset_ids") != sorted(aggregate["dataset_ids"]):
        raise ClaimsAuditError(f"{figure_manifest_path}: figure dataset IDs do not match aggregate")
    if manifest.get("dataset_checksums") != dict(sorted(aggregate["dataset_checksums"].items())):
        raise ClaimsAuditError(f"{figure_manifest_path}: figure checksums do not match aggregate")
    sources = manifest.get("source_json")
    if not isinstance(sources, dict) or not sources:
        raise ClaimsAuditError(f"{figure_manifest_path}: missing JSON source hashes")
    for relative, expected_hash in sorted(sources.items()):
        source_path = root / relative
        if not source_path.is_file() or report._sha256(source_path) != expected_hash:
            raise ClaimsAuditError(f"{source_path}: missing or hash-mismatched figure source JSON")
    figures = manifest.get("figures")
    if not isinstance(figures, dict) or not figures:
        raise ClaimsAuditError(f"{figure_manifest_path}: missing figure file records")
    for filename, metadata in sorted(figures.items()):
        if "synthetic" in filename.lower():
            raise ClaimsAuditError(f"{figure_manifest_path}: synthetic figure name is forbidden: {filename}")
        path = report_root / "figures" / filename
        if not path.is_file() or report._sha256(path) != metadata.get("sha256"):
            raise ClaimsAuditError(f"{path}: missing or hash-mismatched figure")


def audit(root: Path = ROOT) -> None:
    aggregate, frozen, episodes, _ = report.load_inputs(root)
    rendered = report.render_documents(root)
    committed_paths = {
        "README.md": root / "README.md",
        "reports/loop/LOOP_REPORT.md": root / "reports/loop/LOOP_REPORT.md",
    }
    for relative, path in committed_paths.items():
        expected = rendered[relative]
        try:
            actual = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ClaimsAuditError(f"{path}: cannot read generated claim text: {exc}") from exc
        if actual != expected:
            raise ClaimsAuditError(f"{path}: generated text is stale or hand-edited")
    audit_numeric_literals(
        (rendered["README_BLOCK"], rendered["reports/loop/LOOP_REPORT.md"]),
        (aggregate, frozen, *episodes),
    )
    _audit_report_artifacts(root, aggregate)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root holding real Lab Loop JSON")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        audit(args.root)
    except (ClaimsAuditError, report.LoopReportError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print("Lab Loop claim text, numeric sources, figure hashes, and REAL provenance verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
