#!/usr/bin/env python3
"""Evaluate preregistered test assays exactly once with committed dev-only parameters."""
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
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from threadpoolctl import threadpool_limits

from xynapse.loop.config import load_config
from xynapse.loop.metrics import aggregate_episode_metrics
from xynapse.loop.sim import simulate_episode
from scripts.run_loop_benchmark import (
    RealAssay,
    RealBenchmarkError,
    STRATEGY_REGISTRY,
    _git_metadata,
    _load_committed_frozen_params,
    _read_inventory,
    _resolve_commit_sha,
    _sha256_file,
    _source_tree_hash,
    _verify_preregistration,
    load_real_assay,
)


class TestEvaluationError(ValueError):
    """Test evaluation is unregistered, has already run, or produced invalid artifacts."""


_WORKER_ASSAYS: dict[tuple[str, str], Any] = {}
_WORKER_CONFIGS: dict[str, dict[str, Any]] = {}
_WORKER_THREAD_LIMIT: Any = None


def _canonical_json(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    _write_bytes_atomic(path, _canonical_json(payload))


def _write_bytes_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-") or "assay"


def _task_key(task: dict[str, Any]) -> tuple[str, str, str, str, int]:
    return (
        str(task["target"]),
        str(task["assay_id"]),
        str(task["condition"]),
        str(task["strategy"]),
        int(task["seed"]),
    )


def _episode_checkpoint_path(root: Path, task: dict[str, Any]) -> Path:
    target, assay_id, condition, strategy, seed = _task_key(task)
    digest = hashlib.sha256(assay_id.encode("utf-8")).hexdigest()[:12]
    return root / (
        f"{target}__{_slug(assay_id)}-{digest}__{condition}__{strategy}__seed-{seed}.json"
    )


def _initialize_episode_workers(
    assays: dict[tuple[str, str], Any],
    configs: dict[str, dict[str, Any]],
) -> None:
    global _WORKER_ASSAYS, _WORKER_CONFIGS, _WORKER_THREAD_LIMIT
    _WORKER_THREAD_LIMIT = threadpool_limits(limits=1)
    _WORKER_ASSAYS = assays
    _WORKER_CONFIGS = configs


def _checkpoint_metadata(task: dict[str, Any], assay: Any) -> dict[str, Any]:
    return {
        **task["common_metadata"],
        "checkpoint_schema": 1,
        "data_origin": assay.data_origin,
        "dataset_ids": sorted(set(getattr(assay, "dataset_ids", ()))),
        "dataset_checksums": dict(sorted(getattr(assay, "dataset_checksums", {}).items())),
        "protein_id": task["protein_id"],
        "target": task["target"],
        "assay_id": task["assay_id"],
        "condition": task["condition"],
        "strategy": task["strategy"],
        "seed": int(task["seed"]),
        "objective": task["objective"],
        "variance_inflation": float(task["variance_inflation"]),
    }


def _episode_payload(task: dict[str, Any]) -> dict[str, Any]:
    identity = (str(task["target"]), str(task["assay_id"]))
    try:
        assay = _WORKER_ASSAYS[identity]
        config = _WORKER_CONFIGS[str(task["target"])]
    except KeyError as exc:
        raise TestEvaluationError(f"worker is missing real assay/config for {identity}: {exc}") from exc
    episode = simulate_episode(
        assay,
        str(task["strategy"]),
        config,
        seed=int(task["seed"]),
        condition=str(task["condition"]),
        objective=str(task["objective"]),
        variance_inflation=float(task["variance_inflation"]),
    )
    episode.update(task["common_metadata"])
    checkpoint = _checkpoint_metadata(task, assay)
    return {
        "data_origin": checkpoint["data_origin"],
        "dataset_ids": checkpoint["dataset_ids"],
        "dataset_checksums": checkpoint["dataset_checksums"],
        "checkpoint": checkpoint,
        "episode": episode,
    }


def _episode_worker(task: dict[str, Any]) -> str:
    payload = _episode_payload(task)
    path = Path(str(task["checkpoint_path"]))
    _write_json_atomic(path, payload)
    return str(path)


def _contains_nonfinite(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, dict):
        return any(_contains_nonfinite(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_nonfinite(item) for item in value)
    return False


def _read_valid_checkpoint(path: Path, expected_metadata: dict[str, Any]) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TestEvaluationError(f"{path}: cannot read completed test episode checkpoint: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("checkpoint") != expected_metadata:
        raise TestEvaluationError(f"{path}: checkpoint provenance/task metadata differs from the registered test run")
    expected_provenance = {
        "data_origin": expected_metadata["data_origin"],
        "dataset_ids": expected_metadata["dataset_ids"],
        "dataset_checksums": expected_metadata["dataset_checksums"],
    }
    if any(payload.get(field) != expected for field, expected in expected_provenance.items()):
        raise TestEvaluationError(f"{path}: top-level provenance fields differ from checkpoint metadata")
    episode = payload.get("episode")
    if not isinstance(episode, dict) or _contains_nonfinite(episode):
        raise TestEvaluationError(f"{path}: checkpoint episode is malformed or contains non-finite values")
    expected_episode_fields = {
        "data_origin": expected_metadata["data_origin"],
        "dataset_ids": expected_metadata["dataset_ids"],
        "dataset_checksums": expected_metadata["dataset_checksums"],
        "assay_id": expected_metadata["assay_id"],
        "target": expected_metadata["target"],
        "condition": expected_metadata["condition"],
        "strategy": expected_metadata["strategy"],
        "seed": expected_metadata["seed"],
        "split": expected_metadata["split"],
        "prereg_commit": expected_metadata["prereg_commit"],
        "config_hash": expected_metadata["config_hash"],
        "frozen_loop_params_sha256": expected_metadata["frozen_loop_params_sha256"],
        "git_sha": expected_metadata["git_sha"],
        "source_tree_sha256": expected_metadata["source_tree_sha256"],
    }
    if any(episode.get(field) != expected for field, expected in expected_episode_fields.items()):
        raise TestEvaluationError(f"{path}: episode payload does not match its checkpoint provenance")
    if not isinstance(episode.get("metrics"), dict) or not isinstance(episode["metrics"].get("EF@B"), (int, float)):
        raise TestEvaluationError(f"{path}: checkpoint is missing finite primary metric EF@B")
    return payload


def _run_episode_tasks(
    assays: dict[tuple[str, str], Any],
    configs: dict[str, dict[str, Any]],
    tasks: list[dict[str, Any]],
    *,
    checkpoint_dir: Path,
    workers: int,
) -> list[dict[str, Any]]:
    if not tasks:
        raise TestEvaluationError("no registered test episode tasks were constructed")
    if type(workers) is not int or workers < 1:
        raise TestEvaluationError(f"workers must be a positive integer, got {workers!r}")
    keyed_tasks: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    expected_names: set[str] = set()
    for task in tasks:
        key = _task_key(task)
        if key in keyed_tasks:
            raise TestEvaluationError(f"duplicate test task {key}")
        assay = assays.get((str(task["target"]), str(task["assay_id"])))
        if assay is None:
            raise TestEvaluationError(f"no loaded assay for test task {key}")
        keyed_tasks[key] = task
        expected_names.add(_episode_checkpoint_path(checkpoint_dir, task).name)
    existing_names = {path.name for path in checkpoint_dir.glob("*.json")} if checkpoint_dir.is_dir() else set()
    unexpected = sorted(existing_names - expected_names)
    if unexpected:
        raise TestEvaluationError(f"{checkpoint_dir}: unexpected checkpoint files for this registered run: {unexpected}")

    results: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    for key, task in keyed_tasks.items():
        assay = assays[(str(task["target"]), str(task["assay_id"]))]
        path = _episode_checkpoint_path(checkpoint_dir, task)
        task["checkpoint_path"] = str(path)
        if path.is_file():
            results[key] = _read_valid_checkpoint(path, _checkpoint_metadata(task, assay))
        else:
            pending.append(task)

    print(
        f"test episode tasks={len(tasks)} checkpoints_reused={len(results)} pending={len(pending)} workers={workers}",
        flush=True,
    )
    if pending:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        if workers == 1:
            _initialize_episode_workers(assays, configs)
            completed_paths = [_episode_worker(task) for task in pending]
            completed = zip(pending, completed_paths)
            for task, raw_path in completed:
                path = Path(raw_path)
                assay = assays[(str(task["target"]), str(task["assay_id"]))]
                results[_task_key(task)] = _read_valid_checkpoint(path, _checkpoint_metadata(task, assay))
                print(f"test checkpoint saved {len(results)}/{len(tasks)} {path.name}", flush=True)
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_initialize_episode_workers,
                initargs=(assays, configs),
            ) as executor:
                futures = {executor.submit(_episode_worker, task): task for task in pending}
                for future in as_completed(futures):
                    task = futures[future]
                    path = Path(future.result())
                    assay = assays[(str(task["target"]), str(task["assay_id"]))]
                    results[_task_key(task)] = _read_valid_checkpoint(path, _checkpoint_metadata(task, assay))
                    print(f"test checkpoint saved {len(results)}/{len(tasks)} {path.name}", flush=True)

    return [results[_task_key(task)]["episode"] for task in tasks]


def serial_parallel_episode_bytes(
    assays: dict[tuple[str, str], Any],
    configs: dict[str, dict[str, Any]],
    tasks: list[dict[str, Any]],
    *,
    workers: int,
) -> tuple[list[bytes], list[bytes]]:
    """Serialize a small task set both ways to prove deterministic process execution."""
    if not tasks or type(workers) is not int or workers < 2:
        raise TestEvaluationError("serial/parallel parity needs tasks and at least two workers")
    _initialize_episode_workers(assays, configs)
    serial = [_canonical_json(_episode_payload(task)) for task in tasks]
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_initialize_episode_workers,
        initargs=(assays, configs),
    ) as executor:
        parallel = list(executor.map(_episode_payload, tasks))
    return serial, [_canonical_json(payload) for payload in parallel]


def _max_workers(requested: int | None) -> int:
    cpu_count = os.cpu_count() or 1
    maximum = max(1, cpu_count - 2)
    workers = maximum if requested is None else requested
    if type(workers) is not int or workers < 1 or workers > maximum:
        raise TestEvaluationError(
            f"workers must be an integer in [1, {maximum}] to reserve two logical CPUs where possible; got {workers!r}"
        )
    return workers


def _assay_summary(assay: RealAssay) -> dict[str, Any]:
    scored_keys = set(
        assay.candidate_pool.loc[:, ["protein_id", "position", "wt", "mut"]]
        .itertuples(index=False, name=None)
    )
    label_keys = set(assay.labels)
    intersection = len(scored_keys & label_keys)
    values = np.asarray(list(assay.labels.values()), dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise TestEvaluationError(f"{assay.assay_id}: real label table is empty or non-finite")
    return {
        "n_scored": len(scored_keys),
        "n_labels": len(label_keys),
        "n_intersection": intersection,
        "coverage_fraction_of_labels": float(intersection / len(label_keys)),
        "coverage_fraction_of_scored_pool": float(intersection / len(scored_keys)),
        "label_distribution": {
            "n": int(values.size),
            "min": float(np.min(values)),
            "median": float(np.median(values)),
            "max": float(np.max(values)),
        },
    }


def _publish_json(path: Path, payload: dict[str, Any]) -> None:
    content = _canonical_json(payload)
    if path.exists():
        if path.read_bytes() != content:
            raise TestEvaluationError(f"{path}: existing output differs from validated episode checkpoints")
        return
    _write_bytes_atomic(path, content)


def evaluate_test(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config()
    inventory_path = args.inventory.resolve()
    _read_inventory(inventory_path)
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
    out.mkdir(parents=True, exist_ok=True)

    config_hash = _sha256_file(ROOT / "configs/loop.yaml")
    frozen_params_hash: str | None = None
    configs_by_target: dict[str, dict[str, Any]] = {}
    variance_by_target: dict[str, float] = {}
    for target in sorted({row["target"] for row in assignments}):
        parameters, variance_inflation, observed_frozen_hash = _load_committed_frozen_params(
            args.frozen_params.resolve(),
            target=target,
            prereg_commit=prereg_commit,
            config_hash=config_hash,
            config=config,
        )
        if frozen_params_hash is not None and frozen_params_hash != observed_frozen_hash:
            raise TestEvaluationError("test targets resolved different committed frozen parameter checksums")
        frozen_params_hash = observed_frozen_hash
        target_config = deepcopy(config)
        target_config.update(parameters)
        configs_by_target[target] = target_config
        variance_by_target[target] = variance_inflation

    assays: dict[tuple[str, str], RealAssay] = {}
    assay_summaries: list[dict[str, Any]] = []
    dataset_ids: set[str] = set()
    dataset_checksums: dict[str, str] = {}
    for assignment in assignments:
        assay = load_real_assay(
            inventory_path=inventory_path,
            protein_id=assignment["protein_id"],
            target=assignment["target"],
            assay_id=assignment["assay_id"],
            data_root_override=args.data_root,
        )
        if assay.data_origin != "REAL":
            raise TestEvaluationError(f"{assignment['assay_id']}: test data must have data_origin REAL")
        identity = (assignment["target"], assignment["assay_id"])
        if identity in assays:
            raise TestEvaluationError(f"duplicate registered test assay identity {identity}")
        assays[identity] = assay
        assay_summaries.append({
            "protein_id": assignment["protein_id"],
            "target": assignment["target"],
            "assay_id": assignment["assay_id"],
            "objective": assignment["objective"],
            **_assay_summary(assay),
        })
        dataset_ids.update(assay.dataset_ids)
        for name, checksum in assay.dataset_checksums.items():
            dataset_checksums[f"{assignment['assay_id']}:{name}"] = checksum

    mode = "quick" if args.quick else "full"
    seed_count = int(config["n_seeds_quick"] if args.quick else config["n_seeds_full"])
    seeds = [int(config["seed_base"] + offset) for offset in range(seed_count)]
    git_sha, working_tree_dirty = _git_metadata()
    source_hash = _source_tree_hash()
    common_metadata = {
        "split": "test",
        "prereg_commit": prereg_commit,
        "config_hash": config_hash,
        "frozen_loop_params_sha256": frozen_params_hash,
        "git_sha": git_sha,
        "working_tree_dirty": working_tree_dirty,
        "source_tree_sha256": source_hash,
    }
    strategies = sorted(STRATEGY_REGISTRY)
    tasks: list[dict[str, Any]] = []
    for assignment in assignments:
        for condition in ("as_is", "sign_flipped"):
            for strategy in strategies:
                for seed in seeds:
                    tasks.append({
                        "protein_id": assignment["protein_id"],
                        "target": assignment["target"],
                        "assay_id": assignment["assay_id"],
                        "condition": condition,
                        "strategy": strategy,
                        "seed": seed,
                        "objective": assignment["objective"],
                        "variance_inflation": variance_by_target[assignment["target"]],
                        "common_metadata": common_metadata,
                    })

    checkpoint_dir = out / "checkpoints" / "test-episodes"
    episodes = _run_episode_tasks(
        assays,
        configs_by_target,
        tasks,
        checkpoint_dir=checkpoint_dir,
        workers=_max_workers(args.workers),
    )
    if not episodes:
        raise TestEvaluationError("test run produced no per-seed episode JSON")
    frozen_hashes = {episode.get("frozen_loop_params_sha256") for episode in episodes}
    if len(frozen_hashes) != 1 or None in frozen_hashes:
        raise TestEvaluationError("test episodes do not share one committed frozen_loop_params checksum")

    episodes_by_assay: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for episode in episodes:
        key = (str(episode["target"]), str(episode["assay_id"]))
        episodes_by_assay.setdefault(key, []).append(episode)
        episode_path = out / "episodes" / (
            f"{episode['assay_id']}__test__{episode['condition']}__{episode['strategy']}__seed-{episode['seed']}.json"
        )
        _publish_json(episode_path, episode)

    for assignment, summary in zip(assignments, assay_summaries):
        assay_episodes = episodes_by_assay[(assignment["target"], assignment["assay_id"])]
        assay = assays[(assignment["target"], assignment["assay_id"])]
        assay_payload = {
            "data_origin": "REAL",
            "dataset_ids": list(assay.dataset_ids),
            "dataset_checksums": assay.dataset_checksums,
            "assay_data_summary": {key: value for key, value in summary.items() if key not in {"protein_id", "target", "assay_id", "objective"}},
            "protein_id": assignment["protein_id"],
            "target": assignment["target"],
            "assay_id": assignment["assay_id"],
            "split": "test",
            "prereg_commit": prereg_commit,
            "mode": mode,
            "config_hash": config_hash,
            "frozen_loop_params_sha256": frozen_params_hash,
            "variance_inflation": variance_by_target[assignment["target"]],
            "git_sha": git_sha,
            "working_tree_dirty": working_tree_dirty,
            "source_tree_sha256": source_hash,
            "seed_base": int(config["seed_base"]),
            "n_seeds": seed_count,
            "strategy_names": strategies,
            "primary_metric": "EF@B",
            "aggregate": aggregate_episode_metrics(
                assay_episodes,
                bootstrap_B=int(config["bootstrap_B"]),
                seed=int(config["seed_base"]),
            ),
            "episode_count": len(assay_episodes),
        }
        assay_path = out / f"{assignment['protein_id']}__{assignment['assay_id']}__aggregated.json"
        _publish_json(assay_path, assay_payload)

    aggregate_by_target = {
        target: aggregate_episode_metrics(
            [episode for episode in episodes if episode["target"] == target],
            bootstrap_B=int(config["bootstrap_B"]),
            seed=int(config["seed_base"]),
        )
        for target in sorted({episode["target"] for episode in episodes})
    }
    payload = {
        "data_origin": "REAL",
        "dataset_ids": sorted(dataset_ids),
        "dataset_checksums": dataset_checksums,
        "split": "test",
        "prereg_commit": prereg_commit,
        "mode": mode,
        "config_hash": config_hash,
        "frozen_loop_params_sha256": frozen_params_hash,
        "seed_base": int(config["seed_base"]),
        "n_seeds": seed_count,
        "primary_metric": "EF@B",
        "assays": assay_summaries,
        "aggregate_by_target": aggregate_by_target,
        "episode_count": len(episodes),
        "cross_assay_inference": {
            target: (
                "descriptive only" if sum(row["target"] == target for row in assignments) < 6
                else "primary-metric inference eligible"
            )
            for target in sorted({row["target"] for row in assignments})
        },
    }
    _write_json_atomic(aggregate_path, payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=ROOT / "docs/loop/DATA_INVENTORY.json")
    parser.add_argument("--data-root", help="real-data root; defaults to XYNAPSE_DATA_ROOT or verified inventory")
    parser.add_argument("--prereg-commit", required=True, help="committed pre-registration SHA")
    parser.add_argument("--frozen-params", type=Path, default=ROOT / "reports/loop/frozen_loop_params.json")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/loop")
    parser.add_argument("--workers", type=int, help="process count; defaults to CPU count minus two")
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
        "workers": _max_workers(args.workers),
        "checkpoint_directory": str(args.out.resolve() / "checkpoints" / "test-episodes"),
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
