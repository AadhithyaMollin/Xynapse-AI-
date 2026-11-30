#!/usr/bin/env python3
"""Tune preregistered dev assays with resumable, deterministic parallel blocks."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import zlib
from typing import Any

for _thread_variable in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_variable] = "1"

import numpy as np
import pandas as pd
from scipy.stats import norm
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from xynapse.loop.calibration import (
    empirical_coverage,
    estimate_variance_inflation_from_standardized_residuals,
)
from xynapse.loop.config import load_config
from xynapse.loop.sim import simulate_episode
from scripts.run_loop_benchmark import (
    RealBenchmarkError,
    _resolve_commit_sha,
    _sha256_file,
    _source_tree_hash,
    _verify_preregistration,
    load_real_assay,
)


class DevTuningError(ValueError):
    """Dev tuning inputs or output state are invalid."""


_WORKER_CONFIG: dict[str, Any] | None = None
_WORKER_ASSAYS: dict[tuple[str, str, str], Any] = {}
_WORKER_THREAD_LIMIT: Any = None


def _canonical_json(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_bytes(path, _canonical_json(payload))


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DevTuningError(f"{path}: cannot read checkpoint JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise DevTuningError(f"{path}: expected a JSON object")
    return value


def _select_parameters(rows: list[dict[str, Any]], defaults: dict[str, Any]) -> dict[str, Any]:
    if not rows:
        raise DevTuningError("no dev-grid evaluations are available for parameter selection")
    best_score = max(float(row["mean_dev_ef"]) for row in rows)
    tied = [row for row in rows if math.isclose(float(row["mean_dev_ef"]), best_score, rel_tol=0.0, abs_tol=1e-12)]
    return min(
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


def _assay_identity(assignment: dict[str, Any]) -> tuple[str, str, str]:
    return str(assignment["protein_id"]), str(assignment["target"]), str(assignment["assay_id"])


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


def evaluate_setting_assay_block(
    assay: Any,
    assignment: dict[str, Any],
    parameters: dict[str, float | int],
    config: dict[str, Any],
    seeds: list[int],
    setting_index: int,
) -> dict[str, Any]:
    """Evaluate one fixed parameter setting/assay block using explicit seeds."""
    if assignment["split"] != "dev":
        raise DevTuningError(f"{assignment['assay_id']}: tuning blocks must be preregistered dev assays")
    if assay.assay_id != assignment["assay_id"] or assay.target != assignment["target"]:
        raise DevTuningError(f"{assignment['assay_id']}: assay object does not match its registered assignment")
    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        episode_config = deepcopy(config)
        episode_config.update(parameters)
        episode = simulate_episode(
            assay,
            "adaptive_full",
            episode_config,
            seed=seed,
            condition="as_is",
            objective=assignment["objective"],
        )
        per_seed.append({"seed": seed, "EF@B": float(episode["metrics"]["EF@B"])})
    data_ids = sorted(set(getattr(assay, "dataset_ids", ())))
    checksums = dict(sorted(getattr(assay, "dataset_checksums", {}).items()))
    if assay.data_origin == "REAL" and (not data_ids or not checksums):
        raise DevTuningError(f"{assay.assay_id}: REAL block is missing dataset IDs or checksums")
    return {
        "data_origin": assay.data_origin,
        "dataset_ids": data_ids,
        "dataset_checksums": checksums,
        "split": "dev",
        "target": assignment["target"],
        "assay_id": assignment["assay_id"],
        "setting_index": setting_index,
        "parameters": parameters,
        "seeds": seeds,
        "metrics_by_seed": per_seed,
    }


def _evaluate_block_task(task: tuple[Any, ...]) -> dict[str, Any]:
    assay, assignment, parameters, config, seeds, setting_index = task
    with threadpool_limits(limits=1):
        return evaluate_setting_assay_block(assay, assignment, parameters, config, seeds, setting_index)


def serial_parallel_block_bytes(tasks: list[tuple[Any, ...]], *, workers: int) -> tuple[list[bytes], list[bytes]]:
    """Return canonical serial/parallel block JSON bytes for a test-only parity proof."""
    if not tasks or type(workers) is not int or workers < 2:
        raise DevTuningError("serial/parallel parity requires block tasks and at least two worker processes")
    with threadpool_limits(limits=1):
        serial_results = [_evaluate_block_task(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=workers, initializer=_set_worker_thread_limit) as executor:
        parallel_results = list(executor.map(_evaluate_block_task, tasks))
    return (
        [_canonical_json(row) for row in serial_results],
        [_canonical_json(row) for row in parallel_results],
    )


def _set_worker_thread_limit() -> None:
    global _WORKER_THREAD_LIMIT
    _WORKER_THREAD_LIMIT = threadpool_limits(limits=1)


def _initialize_real_workers(assays: list[tuple[dict[str, Any], Any]], config: dict[str, Any]) -> None:
    global _WORKER_CONFIG, _WORKER_ASSAYS, _WORKER_THREAD_LIMIT
    _WORKER_THREAD_LIMIT = threadpool_limits(limits=1)
    _WORKER_CONFIG = config
    _WORKER_ASSAYS = {_assay_identity(assignment): assay for assignment, assay in assays}


def _grid_block_worker(task: tuple[Any, ...]) -> str:
    target, setting_index, parameters, assignment, seeds, config_hash, checkpoint_path = task
    identity = _assay_identity(assignment)
    try:
        assay = _WORKER_ASSAYS[identity]
    except KeyError as exc:
        raise DevTuningError(f"worker has no loaded real assay for {identity}") from exc
    if _WORKER_CONFIG is None:
        raise DevTuningError("worker config was not initialized")
    result = _evaluate_block_task((assay, assignment, parameters, _WORKER_CONFIG, seeds, setting_index))
    if result["target"] != target:
        raise DevTuningError(f"worker target mismatch for {identity}")
    result["config_hash"] = config_hash
    result["checkpoint_schema"] = 1
    path = Path(checkpoint_path)
    _atomic_write_json(path, result)
    return str(path)


def _calibration_block_worker(task: tuple[Any, ...]) -> str:
    assignment, parameters, seeds, config_hash, metadata_path, residual_path = task
    identity = _assay_identity(assignment)
    try:
        assay = _WORKER_ASSAYS[identity]
    except KeyError as exc:
        raise DevTuningError(f"worker has no loaded real assay for calibration block {identity}") from exc
    if _WORKER_CONFIG is None:
        raise DevTuningError("worker config was not initialized")
    scores: list[float] = []
    with threadpool_limits(limits=1):
        for seed in seeds:
            episode_config = deepcopy(_WORKER_CONFIG)
            episode_config.update(parameters)
            calibration_sink: list[tuple[float, float, float]] = []
            simulate_episode(
                assay,
                "adaptive_full",
                episode_config,
                seed=seed,
                condition="as_is",
                objective=assignment["objective"],
                calibration_sink=calibration_sink,
            )
            for value, mean, variance in calibration_sink:
                if not math.isfinite(value) or not math.isfinite(mean) or not math.isfinite(variance) or variance <= 0.0:
                    raise DevTuningError(f"{assay.assay_id}: dev calibration prediction is invalid")
                scores.append(abs(value - mean) / math.sqrt(variance))
    if not scores:
        raise DevTuningError(f"{assay.assay_id}: selected dev calibration block contains no unqueried predictions")
    residual_array = np.asarray(scores, dtype="<f8")
    compressed = zlib.compress(residual_array.tobytes(order="C"), level=9)
    residual_file = Path(residual_path)
    _atomic_write_bytes(residual_file, compressed)
    metadata = {
        "data_origin": "REAL",
        "dataset_ids": sorted(set(assay.dataset_ids)),
        "dataset_checksums": dict(sorted(assay.dataset_checksums.items())),
        "split": "dev",
        "target": assignment["target"],
        "assay_id": assignment["assay_id"],
        "parameters": parameters,
        "seeds": seeds,
        "config_hash": config_hash,
        "standardized_residual_count": int(residual_array.size),
        "residual_file": residual_file.name,
        "residual_file_bytes": len(compressed),
        "residual_file_sha256": _sha256_bytes(compressed),
        "checkpoint_schema": 1,
    }
    _atomic_write_json(Path(metadata_path), metadata)
    return str(metadata_path)


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-") or "assay"


def _assay_digest(assay_id: str) -> str:
    return hashlib.sha256(assay_id.encode("utf-8")).hexdigest()[:12]


def _grid_checkpoint_path(root: Path, setting_index: int, target: str, assay_id: str) -> Path:
    return root / f"grid-setting-{setting_index:02d}__{target}__{_slug(assay_id)}-{_assay_digest(assay_id)}.json"


def _calibration_checkpoint_paths(root: Path, target: str, assay_id: str) -> tuple[Path, Path]:
    stem = f"calibration__{target}__{_slug(assay_id)}-{_assay_digest(assay_id)}"
    return root / f"{stem}.json", root / f"{stem}.zlib"


def _validate_grid_checkpoint(
    path: Path,
    *,
    setting_index: int,
    assignment: dict[str, Any],
    parameters: dict[str, float | int],
    seeds: list[int],
    config_hash: str,
    assay: Any,
) -> dict[str, Any]:
    payload = _read_json(path)
    expected = {
        "data_origin": "REAL",
        "dataset_ids": sorted(set(assay.dataset_ids)),
        "dataset_checksums": dict(sorted(assay.dataset_checksums.items())),
        "split": "dev",
        "target": assignment["target"],
        "assay_id": assignment["assay_id"],
        "setting_index": setting_index,
        "parameters": parameters,
        "seeds": seeds,
        "config_hash": config_hash,
        "checkpoint_schema": 1,
    }
    for field, expected_value in expected.items():
        if payload.get(field) != expected_value:
            raise DevTuningError(f"{path}: checkpoint field {field!r} differs from this registered run")
    metrics = payload.get("metrics_by_seed")
    if not isinstance(metrics, list) or [row.get("seed") for row in metrics if isinstance(row, dict)] != seeds:
        raise DevTuningError(f"{path}: metrics_by_seed does not match the registered seed sequence")
    if any(
        not isinstance(row.get("EF@B"), (int, float)) or not math.isfinite(float(row["EF@B"]))
        for row in metrics
    ):
        raise DevTuningError(f"{path}: metrics_by_seed contains a missing or non-finite EF@B")
    return payload


def _load_calibration_checkpoint(
    metadata_path: Path,
    residual_path: Path,
    *,
    assignment: dict[str, Any],
    parameters: dict[str, float | int],
    seeds: list[int],
    config_hash: str,
    assay: Any,
) -> np.ndarray:
    metadata = _read_json(metadata_path)
    expected = {
        "data_origin": "REAL",
        "dataset_ids": sorted(set(assay.dataset_ids)),
        "dataset_checksums": dict(sorted(assay.dataset_checksums.items())),
        "split": "dev",
        "target": assignment["target"],
        "assay_id": assignment["assay_id"],
        "parameters": parameters,
        "seeds": seeds,
        "config_hash": config_hash,
        "residual_file": residual_path.name,
        "checkpoint_schema": 1,
    }
    for field, expected_value in expected.items():
        if metadata.get(field) != expected_value:
            raise DevTuningError(f"{metadata_path}: checkpoint field {field!r} differs from this selected dev run")
    try:
        compressed = residual_path.read_bytes()
    except OSError as exc:
        raise DevTuningError(f"{residual_path}: missing standardized-residual checkpoint: {exc}") from exc
    if _sha256_bytes(compressed) != metadata.get("residual_file_sha256"):
        raise DevTuningError(f"{residual_path}: checkpoint checksum does not match its metadata")
    try:
        raw = zlib.decompress(compressed)
    except zlib.error as exc:
        raise DevTuningError(f"{residual_path}: invalid compressed residual checkpoint: {exc}") from exc
    count = metadata.get("standardized_residual_count")
    if type(count) is not int or count < 1 or len(raw) != count * 8:
        raise DevTuningError(f"{residual_path}: standardized residual count/byte length mismatch")
    values = np.frombuffer(raw, dtype="<f8").copy()
    if not np.isfinite(values).all() or np.any(values < 0.0):
        raise DevTuningError(f"{residual_path}: standardized residual values must be finite and non-negative")
    return values


def _max_workers(requested: int | None) -> int:
    cpu_count = os.cpu_count() or 1
    maximum = max(1, cpu_count - 2)
    workers = maximum if requested is None else requested
    if type(workers) is not int or workers < 1 or workers > maximum:
        raise DevTuningError(
            f"workers must be an integer in [1, {maximum}] on this machine to leave two CPUs free where possible; got {workers!r}"
        )
    if cpu_count > 3 and workers < 2:
        raise DevTuningError("full dev tuning requires parallel workers on this machine; use at least two workers")
    return workers


def _load_or_run_grid_blocks(
    *,
    checkpoint_root: Path,
    assays: list[tuple[dict[str, Any], Any]],
    config: dict[str, Any],
    grid: list[dict[str, float | int]],
    seeds: list[int],
    config_hash: str,
    workers: int,
) -> dict[tuple[int, str, str], dict[str, Any]]:
    blocks: dict[tuple[int, str, str], dict[str, Any]] = {}
    pending: list[tuple[Any, ...]] = []
    for setting_index, parameters in enumerate(grid):
        for assignment, assay in assays:
            path = _grid_checkpoint_path(checkpoint_root, setting_index, assignment["target"], assignment["assay_id"])
            key = (setting_index, assignment["target"], assignment["assay_id"])
            if path.is_file():
                blocks[key] = _validate_grid_checkpoint(
                    path,
                    setting_index=setting_index,
                    assignment=assignment,
                    parameters=parameters,
                    seeds=seeds,
                    config_hash=config_hash,
                    assay=assay,
                )
                print(f"checkpoint reused {path.name}", flush=True)
            else:
                pending.append((
                    assignment["target"], setting_index, parameters, assignment,
                    seeds, config_hash, str(path),
                ))
    if pending:
        completed = 0
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_real_workers,
            initargs=(assays, config),
        ) as executor:
            futures = {executor.submit(_grid_block_worker, task): task for task in pending}
            for future in as_completed(futures):
                task = futures[future]
                path = Path(future.result())
                assignment = task[3]
                assay = next(assay for row, assay in assays if _assay_identity(row) == _assay_identity(assignment))
                block = _validate_grid_checkpoint(
                    path,
                    setting_index=task[1],
                    assignment=assignment,
                    parameters=task[2],
                    seeds=seeds,
                    config_hash=config_hash,
                    assay=assay,
                )
                blocks[(task[1], task[0], assignment["assay_id"])] = block
                completed += 1
                print(f"checkpoint saved {completed}/{len(pending)} {path.name}", flush=True)
    expected_count = len(grid) * len(assays)
    if len(blocks) != expected_count:
        raise DevTuningError(f"grid checkpoint set incomplete: expected {expected_count}, found {len(blocks)}")
    return blocks


def _load_or_run_calibration_blocks(
    *,
    checkpoint_root: Path,
    assays: list[tuple[dict[str, Any], Any]],
    config: dict[str, Any],
    selected: dict[str, dict[str, Any]],
    seeds: list[int],
    config_hash: str,
    workers: int,
) -> dict[tuple[str, str], np.ndarray]:
    residuals: dict[tuple[str, str], np.ndarray] = {}
    pending: list[tuple[Any, ...]] = []
    for assignment, assay in assays:
        target = assignment["target"]
        parameters = selected[target]["parameters"]
        metadata_path, residual_path = _calibration_checkpoint_paths(
            checkpoint_root, target, assignment["assay_id"]
        )
        key = (target, assignment["assay_id"])
        if metadata_path.is_file():
            residuals[key] = _load_calibration_checkpoint(
                metadata_path,
                residual_path,
                assignment=assignment,
                parameters=parameters,
                seeds=seeds,
                config_hash=config_hash,
                assay=assay,
            )
            print(f"checkpoint reused {metadata_path.name}", flush=True)
        else:
            pending.append((
                assignment, parameters, seeds, config_hash,
                str(metadata_path), str(residual_path),
            ))
    if pending:
        completed = 0
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_real_workers,
            initargs=(assays, config),
        ) as executor:
            futures = {executor.submit(_calibration_block_worker, task): task for task in pending}
            for future in as_completed(futures):
                task = futures[future]
                metadata_path = Path(future.result())
                assignment = task[0]
                assay = next(assay for row, assay in assays if _assay_identity(row) == _assay_identity(assignment))
                residual_path = Path(task[5])
                residuals[(assignment["target"], assignment["assay_id"])] = _load_calibration_checkpoint(
                    metadata_path,
                    residual_path,
                    assignment=assignment,
                    parameters=task[1],
                    seeds=seeds,
                    config_hash=config_hash,
                    assay=assay,
                )
                completed += 1
                print(f"checkpoint saved calibration {completed}/{len(pending)} {metadata_path.name}", flush=True)
    return residuals


def _final_payloads(
    *,
    assays: list[tuple[dict[str, Any], Any]],
    config: dict[str, Any],
    grid: list[dict[str, float | int]],
    blocks: dict[tuple[int, str, str], dict[str, Any]],
    calibration_residuals: dict[tuple[str, str], np.ndarray],
    seed_values: list[int],
    config_hash: str,
    prereg_commit: str,
    mode: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    tuning_by_target: dict[str, list[dict[str, Any]]] = {}
    for target in sorted({assignment["target"] for assignment, _ in assays}):
        target_assays = [(assignment, assay) for assignment, assay in assays if assignment["target"] == target]
        evaluations = []
        for setting_index, parameters in enumerate(grid):
            per_assay = []
            for assignment, _assay in target_assays:
                block = blocks[(setting_index, target, assignment["assay_id"])]
                seed_scores = [float(row["EF@B"]) for row in block["metrics_by_seed"]]
                per_assay.append({
                    "assay_id": assignment["assay_id"],
                    "n_seeds": len(seed_values),
                    "mean_EF@B": float(np.mean(seed_scores)),
                })
            evaluations.append({
                "parameters": parameters,
                "mean_dev_ef": float(np.mean([row["mean_EF@B"] for row in per_assay])),
                "per_assay": per_assay,
            })
        tuning_by_target[target] = evaluations

    selected: dict[str, dict[str, Any]] = {}
    z_value = float(norm.ppf((1.0 + float(config["interval_nominal"])) / 2.0))
    for target in sorted(tuning_by_target):
        defaults = {
            "ucb_beta": float(config["ucb_beta"]),
            "explore_frac": float(config["explore_frac"]),
            "max_per_position": int(config["max_per_position"]),
        }
        chosen = _select_parameters(tuning_by_target[target], defaults)
        chunks = [
            calibration_residuals[(target, assignment["assay_id"])]
            for assignment, _assay in assays
            if assignment["target"] == target
        ]
        standardized = np.concatenate(chunks)
        inflation = estimate_variance_inflation_from_standardized_residuals(
            standardized,
            nominal=float(config["interval_nominal"]),
        )
        selected[target] = {
            "parameters": chosen["parameters"],
            "mean_dev_ef": float(chosen["mean_dev_ef"]),
            "per_assay_mean_EF@B": chosen["per_assay"],
            "n_grid_evaluations": len(tuning_by_target[target]),
            "variance_inflation": inflation,
            "calibration_predictions": int(standardized.size),
            "dev_interval_coverage_before_inflation": empirical_coverage(
                standardized, np.zeros_like(standardized), np.full_like(standardized, z_value)
            ),
            "dev_interval_coverage_after_inflation": empirical_coverage(
                standardized, np.zeros_like(standardized), np.full_like(standardized, z_value * inflation)
            ),
        }

    dataset_ids = sorted({dataset_id for _, assay in assays for dataset_id in assay.dataset_ids})
    dataset_checksums: dict[str, str] = {}
    assay_inventory = []
    for assignment, assay in assays:
        assay_inventory.append(_assay_inventory_record(assay, assignment))
        for name, digest in assay.dataset_checksums.items():
            dataset_checksums[f"{assay.assay_id}:{name}"] = digest
    selection_rule = (
        "maximize the unweighted mean of per-assay adaptive_full EF@B over as_is dev episodes; "
        "exact ties prefer registered defaults, then closest defaults, then stable numeric order"
    )
    source_hash = _source_tree_hash()
    dev_payload = {
        "data_origin": "REAL",
        "dataset_ids": dataset_ids,
        "dataset_checksums": dataset_checksums,
        "split": "dev",
        "prereg_commit": prereg_commit,
        "mode": mode,
        "n_seeds": len(seed_values),
        "seed_values": seed_values,
        "config_hash": config_hash,
        "source_tree_sha256": source_hash,
        "assays": assay_inventory,
        "selection_rule": selection_rule,
        "grid_evaluations": {target: tuning_by_target[target] for target in sorted(tuning_by_target)},
        "selected_parameters": selected,
    }
    frozen_payload = {
        "data_origin": "REAL",
        "dataset_ids": dataset_ids,
        "dataset_checksums": dataset_checksums,
        "split": "dev",
        "prereg_commit": prereg_commit,
        "config_hash": config_hash,
        "source_tree_sha256": source_hash,
        "mode": mode,
        "n_seeds": len(seed_values),
        "seed_values": seed_values,
        "selection_rule": selection_rule,
        "selection": selected,
        "dev_tuning_artifact": "dev_tuning.json",
    }
    return dev_payload, frozen_payload


def tune_dev(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    config = load_config()
    config_hash = _sha256_file(ROOT / "configs/loop.yaml")
    prereg_commit = _resolve_commit_sha(args.prereg_commit)
    assignments = [row for row in config["proteins"]["benchmark"] if row["split"] == "dev"]
    if not assignments:
        raise DevTuningError("configs/loop.yaml contains no preregistered dev assignments")
    for assignment in assignments:
        _verify_preregistration(
            prereg_commit,
            protein_id=assignment["protein_id"],
            target=assignment["target"],
            assay_id=assignment["assay_id"],
            split="dev",
            objective=assignment["objective"],
        )
    assays = [
        (assignment, load_real_assay(
            inventory_path=args.inventory.resolve(),
            protein_id=assignment["protein_id"],
            target=assignment["target"],
            assay_id=assignment["assay_id"],
            data_root_override=args.data_root,
        ))
        for assignment in assignments
    ]
    if any(assignment["split"] != "dev" for assignment, _assay in assays):
        raise DevTuningError("test or demo-only assays are forbidden from dev tuning")
    seed_count = int(config["n_seeds_quick"] if args.quick else config["n_seeds_full"])
    seeds = [int(config["seed_base"] + offset) for offset in range(seed_count)]
    grid = _grid(config)
    workers = _max_workers(args.workers)
    mode = "quick" if args.quick else "full"
    checkpoint_root = args.out / "checkpoints" / f"dev-{mode}"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    blocks = _load_or_run_grid_blocks(
        checkpoint_root=checkpoint_root,
        assays=assays,
        config=config,
        grid=grid,
        seeds=seeds,
        config_hash=config_hash,
        workers=workers,
    )

    # Selection is deterministic from the completed grid checkpoints; calibration resumes by assay block too.
    provisional: dict[str, dict[str, Any]] = {}
    for target in sorted({assignment["target"] for assignment, _ in assays}):
        target_rows = []
        target_assays = [(assignment, assay) for assignment, assay in assays if assignment["target"] == target]
        for setting_index, parameters in enumerate(grid):
            per_assay = []
            for assignment, _assay in target_assays:
                metrics = blocks[(setting_index, target, assignment["assay_id"])]["metrics_by_seed"]
                per_assay.append({
                    "assay_id": assignment["assay_id"],
                    "mean_EF@B": float(np.mean([row["EF@B"] for row in metrics])),
                })
            target_rows.append({
                "parameters": parameters,
                "mean_dev_ef": float(np.mean([row["mean_EF@B"] for row in per_assay])),
                "per_assay": per_assay,
            })
        defaults = {
            "ucb_beta": float(config["ucb_beta"]),
            "explore_frac": float(config["explore_frac"]),
            "max_per_position": int(config["max_per_position"]),
        }
        provisional[target] = _select_parameters(target_rows, defaults)

    calibration_residuals = _load_or_run_calibration_blocks(
        checkpoint_root=checkpoint_root,
        assays=assays,
        config=config,
        selected=provisional,
        seeds=seeds,
        config_hash=config_hash,
        workers=workers,
    )
    dev_payload, frozen_payload = _final_payloads(
        assays=assays,
        config=config,
        grid=grid,
        blocks=blocks,
        calibration_residuals=calibration_residuals,
        seed_values=seeds,
        config_hash=config_hash,
        prereg_commit=prereg_commit,
        mode=mode,
    )
    tuning_path = args.out / "dev_tuning.json"
    frozen_path = args.out / "frozen_loop_params.json"
    for path, payload in ((tuning_path, dev_payload), (frozen_path, frozen_payload)):
        expected_bytes = _canonical_json(payload)
        if path.exists():
            if path.read_bytes() != expected_bytes:
                raise DevTuningError(f"{path}: existing final artifact differs from completed checkpoints; refusing overwrite")
        else:
            _atomic_write_bytes(path, expected_bytes)
    return dev_payload, frozen_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=ROOT / "docs/loop/DATA_INVENTORY.json")
    parser.add_argument("--data-root", help="real-data root; defaults to XYNAPSE_DATA_ROOT or verified inventory")
    parser.add_argument("--prereg-commit", required=True, help="committed split/preregistration commit SHA")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/loop")
    parser.add_argument(
        "--workers", type=int, help="process count; defaults to CPU count minus two and may not use those reserved CPUs"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="use configured quick seed count for dev grid")
    mode.add_argument("--full", action="store_true", help="use configured full seed count for dev grid")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        with threadpool_limits(limits=1):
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
        "workers": _max_workers(args.workers),
        "checkpoint_directory": str(args.out / "checkpoints" / f"dev-{dev['mode']}"),
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
