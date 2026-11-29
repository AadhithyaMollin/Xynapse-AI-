#!/usr/bin/env python3
"""Evaluate preregistered test assays exactly once with committed dev-only parameters."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from xynapse.loop.config import load_config
from xynapse.loop.metrics import aggregate_episode_metrics
from scripts.run_loop_benchmark import (
    RealBenchmarkError,
    _read_inventory,
    _resolve_commit_sha,
    _sha256_file,
    _verify_preregistration,
    run_benchmark,
)


class TestEvaluationError(ValueError):
    """Test evaluation is unregistered, has already run, or produced invalid artifacts."""


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def evaluate_test(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config()
    inventory = _read_inventory(args.inventory.resolve())
    prereg_commit = _resolve_commit_sha(args.prereg_commit)
    assignments = [row for row in config["proteins"]["benchmark"] if row["split"] == "test"]
    if not assignments:
        raise TestEvaluationError("configs/loop.yaml contains no preregistered test assignments")
    for assignment in assignments:
        _verify_preregistration(
            prereg_commit,
            protein_id=assignment["protein_id"],
            target=assignment["target"],
            assay_id=assignment["assay_id"],
            split="test",
            objective=assignment["objective"],
        )
    out = args.out.resolve()
    aggregate_path = out / "aggregated.json"
    if aggregate_path.exists():
        raise TestEvaluationError(f"{aggregate_path}: test evaluation already exists; refusing a second test run")
    expected_files = [
        out / f"{row['protein_id']}__{row['assay_id']}__aggregated.json"
        for row in assignments
    ]
    if any(path.exists() for path in expected_files):
        found = [str(path) for path in expected_files if path.exists()]
        raise TestEvaluationError(f"partial or previous test outputs already exist: {found}")
    episode_dir = out / "episodes"
    if episode_dir.exists() and any("__test__" in path.name for path in episode_dir.glob("*.json")):
        raise TestEvaluationError(f"{episode_dir}: test episode files already exist; refusing a second test run")

    out.mkdir(parents=True, exist_ok=True)
    all_episodes: list[dict[str, Any]] = []
    assay_summaries: list[dict[str, Any]] = []
    dataset_ids: set[str] = set()
    dataset_checksums: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="lab-loop-test-", dir=out.parent) as temporary:
        stage = Path(temporary)
        for assignment in assignments:
            namespace = argparse.Namespace(
                inventory=args.inventory,
                data_root=args.data_root,
                pool=None,
                provenance=None,
                protein=assignment["protein_id"],
                target=assignment["target"],
                assay_id=assignment["assay_id"],
                split="test",
                prereg_commit=prereg_commit,
                frozen_params=args.frozen_params,
                objective=assignment["objective"],
                quick=args.quick,
                full=not args.quick,
                out=stage,
            )
            result = run_benchmark(namespace)
            assay_summaries.append({
                "protein_id": assignment["protein_id"],
                "target": assignment["target"],
                "assay_id": assignment["assay_id"],
                "objective": assignment["objective"],
                **result["assay_data_summary"],
            })
            dataset_ids.update(result["dataset_ids"])
            for name, checksum in result["dataset_checksums"].items():
                inventory_key = f"{assignment['assay_id']}:{name}"
                dataset_checksums[inventory_key] = checksum
        for path in sorted((stage / "episodes").glob("*.json")):
            all_episodes.append(json.loads(path.read_text(encoding="utf-8")))
        if not all_episodes:
            raise TestEvaluationError("test run produced no per-seed episode JSON")
        frozen_params_hashes = {episode.get("frozen_loop_params_sha256") for episode in all_episodes}
        if len(frozen_params_hashes) != 1 or None in frozen_params_hashes:
            raise TestEvaluationError("test episodes do not share one committed frozen_loop_params checksum")
        aggregate_by_target = {
            target: aggregate_episode_metrics(
                [episode for episode in all_episodes if episode["target"] == target],
                bootstrap_B=int(config["bootstrap_B"]),
                seed=int(config["seed_base"]),
            )
            for target in sorted({episode["target"] for episode in all_episodes})
        }
        payload = {
            "data_origin": "REAL",
            "dataset_ids": sorted(dataset_ids),
            "dataset_checksums": dataset_checksums,
            "split": "test",
            "prereg_commit": prereg_commit,
            "mode": "quick" if args.quick else "full",
            "config_hash": _sha256_file(ROOT / "configs/loop.yaml"),
            "frozen_loop_params_sha256": next(iter(frozen_params_hashes)),
            "seed_base": int(config["seed_base"]),
            "n_seeds": int(config["n_seeds_quick"] if args.quick else config["n_seeds_full"]),
            "primary_metric": "EF@B",
            "assays": assay_summaries,
            "aggregate_by_target": aggregate_by_target,
            "episode_count": len(all_episodes),
            "cross_assay_inference": {
                target: (
                    "descriptive only" if sum(row["target"] == target for row in assignments) < 6
                    else "primary-metric inference eligible"
                )
                for target in sorted({row["target"] for row in assignments})
            },
        }
        staged_paths = sorted(path for path in stage.rglob("*.json") if path.is_file())
        if any((out / path.relative_to(stage)).exists() for path in staged_paths):
            collisions = [str(out / path.relative_to(stage)) for path in staged_paths if (out / path.relative_to(stage)).exists()]
            raise TestEvaluationError(f"test artifact path collision: {collisions}")
        for path in staged_paths:
            destination = out / path.relative_to(stage)
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, destination)
        _write_json(aggregate_path, payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=ROOT / "docs/loop/DATA_INVENTORY.json")
    parser.add_argument("--data-root", help="real-data root; defaults to XYNAPSE_DATA_ROOT or verified inventory")
    parser.add_argument("--prereg-commit", required=True, help="committed pre-registration SHA")
    parser.add_argument("--frozen-params", type=Path, default=ROOT / "reports/loop/frozen_loop_params.json")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/loop")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="use the configured quick seed count")
    mode.add_argument("--full", action="store_true", help="use the configured full seed count")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        payload = evaluate_test(args)
    except (TestEvaluationError, RealBenchmarkError, ValueError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "data_origin": payload["data_origin"],
        "aggregated_json": str(args.out.resolve() / "aggregated.json"),
        "dataset_ids": payload["dataset_ids"],
        "assay_count": len(payload["assays"]),
        "episode_count": payload["episode_count"],
        "frozen_loop_params_sha256": payload["frozen_loop_params_sha256"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
