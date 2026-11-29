#!/usr/bin/env python3
"""Tune only the preregistered dev assays and write the frozen real-data parameters."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from xynapse.loop.calibration import empirical_coverage, estimate_variance_inflation, prediction_interval
from xynapse.loop.config import load_config
from xynapse.loop.sim import simulate_episode
from scripts.run_loop_benchmark import (
    RealBenchmarkError,
    _sha256_file,
    _resolve_commit_sha,
    _source_tree_hash,
    _verify_preregistration,
    load_real_assay,
)


class DevTuningError(ValueError):
    """Dev tuning inputs or output state are invalid."""


def _select_parameters(
    rows: list[dict[str, Any]], defaults: dict[str, Any]
) -> dict[str, Any]:
    if not rows:
        raise DevTuningError("no dev-grid evaluations are available for parameter selection")
    best_score = max(float(row["mean_dev_ef"]) for row in rows)
    tied = [row for row in rows if math.isclose(float(row["mean_dev_ef"]), best_score, rel_tol=0.0, abs_tol=1e-12)]
    selected = min(
        tied,
        key=lambda row: (
            sum(row["parameters"][key] != defaults[key] for key in ("ucb_beta", "explore_frac", "max_per_position")),
            abs(float(row["parameters"]["ucb_beta"]) - float(defaults["ucb_beta"])),
            abs(float(row["parameters"]["explore_frac"]) - float(defaults["explore_frac"])),
            abs(int(row["parameters"]["max_per_position"]) - int(defaults["max_per_position"])),
            float(row["parameters"]["ucb_beta"]),
            float(row["parameters"]["explore_frac"]),
            int(row["parameters"]["max_per_position"]),
        ),
    )
    return selected


def _grid(config: dict[str, Any]) -> list[dict[str, float | int]]:
    values = config["dev_grid"]
    return [
        {"ucb_beta": float(beta), "explore_frac": float(explore), "max_per_position": int(cap)}
        for beta in values["ucb_beta"]
        for explore in values["explore_frac"]
        for cap in values["max_per_position"]
    ]


def _key_set(frame: pd.DataFrame) -> set[tuple[str, int, str, str]]:
    return {
        (str(protein), int(position), str(wt), str(mut))
        for protein, position, wt, mut in frame[["protein_id", "position", "wt", "mut"]].itertuples(index=False, name=None)
    }


def _assay_inventory_record(assay: Any, assignment: dict[str, Any]) -> dict[str, Any]:
    pool_keys = _key_set(assay.candidate_pool)
    intersection = pool_keys & set(assay.labels)
    label_values = np.asarray(list(assay.labels.values()), dtype=np.float64)
    return {
        "protein_id": assignment["protein_id"],
        "target": assignment["target"],
        "assay_id": assignment["assay_id"],
        "split": assignment["split"],
        "n_scored": len(pool_keys),
        "n_labels": len(assay.labels),
        "n_intersection": len(intersection),
        "coverage_fraction_of_labels": float(len(intersection) / len(assay.labels)),
        "coverage_fraction_of_scored_pool": float(len(intersection) / len(pool_keys)),
        "label_distribution": {
            "n": int(label_values.size),
            "min": float(np.min(label_values)),
            "median": float(np.median(label_values)),
            "max": float(np.max(label_values)),
        },
        "dataset_ids": list(assay.dataset_ids),
        "dataset_checksums": assay.dataset_checksums,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def tune_dev(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    inventory_path = args.inventory.resolve()
    config = load_config()
    config_hash = _sha256_file(ROOT / "configs/loop.yaml")
    assignments = [row for row in config["proteins"]["benchmark"] if row["split"] == "dev"]
    if not assignments:
        raise DevTuningError("configs/loop.yaml contains no preregistered dev assignments")
    for assignment in assignments:
        _verify_preregistration(
            args.prereg_commit,
            protein_id=assignment["protein_id"],
            target=assignment["target"],
            assay_id=assignment["assay_id"],
            split="dev",
            objective=assignment["objective"],
        )
    assays = [
        (assignment, load_real_assay(
            inventory_path=inventory_path,
            protein_id=assignment["protein_id"],
            target=assignment["target"],
            assay_id=assignment["assay_id"],
            data_root_override=args.data_root,
        ))
        for assignment in assignments
    ]
    seed_count = int(config["n_seeds_quick"] if args.quick else config["n_seeds_full"])
    grid = _grid(config)
    tuning_by_target: dict[str, list[dict[str, Any]]] = {}
    for target in sorted({assignment["target"] for assignment, _ in assays}):
        target_assays = [(assignment, assay) for assignment, assay in assays if assignment["target"] == target]
        evaluations: list[dict[str, Any]] = []
        for parameters in grid:
            per_assay: list[dict[str, Any]] = []
            for assignment, assay in target_assays:
                seed_metrics = []
                for seed_offset in range(seed_count):
                    episode_config = deepcopy(config)
                    episode_config.update(parameters)
                    episode = simulate_episode(
                        assay,
                        "adaptive_full",
                        episode_config,
                        seed=int(config["seed_base"] + seed_offset),
                        condition="as_is",
                        objective=assignment["objective"],
                    )
                    seed_metrics.append(float(episode["metrics"]["EF@B"]))
                per_assay.append({
                    "assay_id": assay.assay_id,
                    "n_seeds": seed_count,
                    "mean_EF@B": float(np.mean(seed_metrics)),
                })
            evaluations.append({
                "parameters": parameters,
                "mean_dev_ef": float(np.mean([row["mean_EF@B"] for row in per_assay])),
                "per_assay": per_assay,
            })
        tuning_by_target[target] = evaluations

    selection: dict[str, Any] = {}
    for target in sorted(tuning_by_target):
        target_assays = [(assignment, assay) for assignment, assay in assays if assignment["target"] == target]
        defaults = {
            "ucb_beta": float(config["ucb_beta"]),
            "explore_frac": float(config["explore_frac"]),
            "max_per_position": int(config["max_per_position"]),
        }
        chosen = _select_parameters(tuning_by_target[target], defaults)
        records: list[tuple[float, float, float]] = []
        for assignment, assay in target_assays:
            for seed_offset in range(seed_count):
                episode_config = deepcopy(config)
                episode_config.update(chosen["parameters"])
                simulate_episode(
                    assay,
                    "adaptive_full",
                    episode_config,
                    seed=int(config["seed_base"] + seed_offset),
                    condition="as_is",
                    objective=assignment["objective"],
                    calibration_sink=records,
                )
        calibration_frame = pd.DataFrame(records, columns=("value", "mean", "total_variance"))
        calibration_frame.insert(0, "split", "dev")
        inflation = estimate_variance_inflation(
            calibration_frame,
            nominal=float(config["interval_nominal"]),
        )
        lower, upper = prediction_interval(
            calibration_frame["mean"].to_numpy(),
            calibration_frame["total_variance"].to_numpy(),
            nominal=float(config["interval_nominal"]),
        )
        lower_cal, upper_cal = prediction_interval(
            calibration_frame["mean"].to_numpy(),
            calibration_frame["total_variance"].to_numpy(),
            nominal=float(config["interval_nominal"]),
            variance_inflation=inflation,
        )
        selection[target] = {
            "parameters": chosen["parameters"],
            "mean_dev_ef": float(chosen["mean_dev_ef"]),
            "per_assay_mean_EF@B": chosen["per_assay"],
            "n_grid_evaluations": len(tuning_by_target[target]),
            "variance_inflation": inflation,
            "calibration_predictions": int(len(calibration_frame)),
            "dev_interval_coverage_before_inflation": empirical_coverage(
                calibration_frame["value"].to_numpy(), lower, upper
            ),
            "dev_interval_coverage_after_inflation": empirical_coverage(
                calibration_frame["value"].to_numpy(), lower_cal, upper_cal
            ),
        }

    data_ids = sorted({dataset_id for _, assay in assays for dataset_id in assay.dataset_ids})
    checksums: dict[str, str] = {}
    assay_inventory = []
    for assignment, assay in assays:
        assay_inventory.append(_assay_inventory_record(assay, assignment))
        for name, digest in assay.dataset_checksums.items():
            checksums[f"{assay.assay_id}:{name}"] = digest
    prereg_full = _resolve_commit_sha(args.prereg_commit)
    dev_payload = {
        "data_origin": "REAL",
        "dataset_ids": data_ids,
        "dataset_checksums": checksums,
        "split": "dev",
        "prereg_commit": prereg_full,
        "mode": "quick" if args.quick else "full",
        "n_seeds": seed_count,
        "config_hash": config_hash,
        "source_tree_sha256": _source_tree_hash(),
        "assays": assay_inventory,
        "selection_rule": "maximize the unweighted mean of per-assay adaptive_full EF@B over as_is dev episodes; exact ties prefer registered defaults, then closest defaults, then stable numeric order",
        "grid_evaluations": {
            target: tuning_by_target[target] for target in sorted(tuning_by_target)
        },
        "selected_parameters": selection,
    }
    frozen_payload = {
        "data_origin": "REAL",
        "dataset_ids": data_ids,
        "dataset_checksums": checksums,
        "split": "dev",
        "prereg_commit": prereg_full,
        "config_hash": config_hash,
        "source_tree_sha256": _source_tree_hash(),
        "mode": "quick" if args.quick else "full",
        "n_seeds": seed_count,
        "selection_rule": dev_payload["selection_rule"],
        "selection": selection,
        "dev_tuning_artifact": "dev_tuning.json",
    }
    tuning_path = args.out / "dev_tuning.json"
    frozen_path = args.out / "frozen_loop_params.json"
    if tuning_path.exists() or frozen_path.exists():
        raise DevTuningError(
            f"{args.out}: refusing to overwrite existing dev tuning/frozen artifacts; preserve and inspect them first"
        )
    _write_json(tuning_path, dev_payload)
    _write_json(frozen_path, frozen_payload)
    return dev_payload, frozen_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=ROOT / "docs/loop/DATA_INVENTORY.json")
    parser.add_argument("--data-root", help="real-data root; defaults to XYNAPSE_DATA_ROOT or the verified inventory")
    parser.add_argument("--prereg-commit", required=True, help="committed split/preregistration commit SHA")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/loop")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="use configured quick seed count for dev grid")
    mode.add_argument("--full", action="store_true", help="use configured full seed count for dev grid")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        dev, frozen = tune_dev(args)
    except (DevTuningError, RealBenchmarkError, ValueError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "data_origin": "REAL",
        "dev_tuning": str(args.out / "dev_tuning.json"),
        "frozen_loop_params": str(args.out / "frozen_loop_params.json"),
        "targets": sorted(frozen["selection"]),
        "n_dev_assays": len(dev["assays"]),
        "n_seeds": dev["n_seeds"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
