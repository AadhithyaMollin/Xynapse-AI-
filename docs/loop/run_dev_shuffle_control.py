"""Run a read-only REAL dev-only label-shuffle negative control.

This diagnostic never loads test assignments, calls the held-out evaluator, or
writes benchmark/report artifacts. It loads only registered dev assays through
the provenance-checked real-data loader and uses dev-frozen parameters.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.run_loop_benchmark import RealAssay, load_real_assay  # noqa: E402
from xynapse.loop.config import load_config  # noqa: E402
from xynapse.loop.sim import simulate_episode  # noqa: E402

_WORKER_ASSAYS: dict[tuple[str, str], RealAssay] = {}
_WORKER_CONFIGS: dict[str, dict[str, Any]] = {}
_WORKER_INFLATION: dict[str, float] = {}
_WORKER_THREAD_LIMIT: Any = None


def initialize(assays: dict[tuple[str, str], RealAssay], configs: dict[str, dict[str, Any]], inflation: dict[str, float]) -> None:
    global _WORKER_ASSAYS, _WORKER_CONFIGS, _WORKER_INFLATION, _WORKER_THREAD_LIMIT
    _WORKER_THREAD_LIMIT = threadpool_limits(limits=1)
    _WORKER_ASSAYS = assays
    _WORKER_CONFIGS = configs
    _WORKER_INFLATION = inflation


def run_one(task: tuple[str, str, int, str]) -> tuple[str, int, float]:
    target, assay_id, seed, objective = task
    assay = _WORKER_ASSAYS[(target, assay_id)]
    ordered_keys = sorted(assay.labels)
    original_values = np.asarray([assay.labels[key] for key in ordered_keys], dtype=np.float64)
    assay_hash = int.from_bytes(hashlib.sha256(assay_id.encode("utf-8")).digest()[:8], "big")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), assay_hash]))
    shuffled_values = original_values[rng.permutation(len(original_values))]
    shuffled_labels = {key: float(value) for key, value in zip(ordered_keys, shuffled_values)}
    shuffled_assay = RealAssay(
        assay_id=assay.assay_id,
        target=assay.target,
        candidate_pool=assay.candidate_pool,
        feature_matrix=assay.feature_matrix,
        feature_names=assay.feature_names,
        anchor_values=assay.anchor_values,
        labels=shuffled_labels,
        data_origin=assay.data_origin,
        dataset_ids=assay.dataset_ids,
        dataset_checksums=assay.dataset_checksums,
    )
    episode = simulate_episode(
        shuffled_assay,
        "adaptive_full",
        _WORKER_CONFIGS[target],
        seed=int(seed),
        condition="as_is",
        objective=objective,
        variance_inflation=_WORKER_INFLATION[target],
    )
    return assay_id, int(seed), float(episode["metrics"]["EF@B"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--inventory", type=Path, default=ROOT / "docs/loop/DATA_INVENTORY.json")
    parser.add_argument("--frozen-params", type=Path, default=ROOT / "reports/loop/frozen_loop_params.json")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) - 2))
    args = parser.parse_args()

    config = load_config()
    inventory_path = args.inventory.resolve()
    frozen_path = args.frozen_params.resolve()
    frozen = json.loads(frozen_path.read_text())
    if frozen.get("data_origin") != "REAL" or frozen.get("split") != "dev":
        raise ValueError(f"{frozen_path}: expected data_origin REAL and split dev")
    expected_hash = frozen.get("frozen_loop_params_sha256")
    actual_hash = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    # The artifact does not self-contain a checksum; compare with the immutable test aggregate.
    aggregate = json.loads((ROOT / "reports/loop/aggregated.json").read_text())
    if actual_hash != aggregate.get("frozen_loop_params_sha256"):
        raise ValueError(f"Frozen parameter checksum differs from the saved evaluation: {actual_hash}")
    if expected_hash and expected_hash != actual_hash:
        raise ValueError(f"{frozen_path}: self-recorded hash does not match file bytes")

    dev_assignments = [row for row in config["proteins"]["benchmark"] if row["split"] == "dev"]
    test_assignments = [row for row in config["proteins"]["benchmark"] if row["split"] == "test"]
    if not dev_assignments or not test_assignments:
        raise ValueError("Expected registered dev and test assignments in configs/loop.yaml")
    dev_ids = {row["assay_id"] for row in dev_assignments}
    if not set(frozen["dataset_ids"]) <= dev_ids:
        raise ValueError("Frozen parameter artifact includes a non-dev assay")
    seeds = [int(config["seed_base"] + offset) for offset in range(int(config["n_seeds_full"]))]
    configs: dict[str, dict[str, Any]] = {}
    inflation: dict[str, float] = {}
    for target in sorted({row["target"] for row in dev_assignments}):
        selected = frozen["selection"][target]
        target_config = deepcopy(config)
        target_config.update(selected["parameters"])
        configs[target] = target_config
        inflation[target] = float(selected["variance_inflation"])

    assays: dict[tuple[str, str], RealAssay] = {}
    for assignment in dev_assignments:
        assay = load_real_assay(
            inventory_path=inventory_path,
            protein_id=assignment["protein_id"],
            target=assignment["target"],
            assay_id=assignment["assay_id"],
            data_root_override=str(args.data_root.resolve()),
        )
        if assay.data_origin != "REAL":
            raise ValueError(f"{assignment['assay_id']}: dev control input is not REAL")
        assays[(assignment["target"], assignment["assay_id"])] = assay

    tasks = [
        (row["target"], row["assay_id"], seed, row["objective"])
        for row in dev_assignments
        for seed in seeds
    ]
    maximum = max(1, (os.cpu_count() or 1) - 2)
    workers = min(args.workers, maximum)
    if workers < 1:
        raise ValueError(f"workers must be positive; received {args.workers}")
    results: dict[str, list[float]] = {row["assay_id"]: [] for row in dev_assignments}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=initialize,
        initargs=(assays, configs, inflation),
    ) as executor:
        futures = [executor.submit(run_one, task) for task in tasks]
        for future in as_completed(futures):
            assay_id, _seed, ef = future.result()
            results[assay_id].append(ef)

    bootstrap_B = int(config["bootstrap_B"])
    seed_base = int(config["seed_base"])
    print("control=REAL_DEV_LABEL_SHUFFLE")
    print(f"frozen_loop_params={frozen_path}")
    print(f"frozen_loop_params_sha256={actual_hash}")
    print(f"inventory={inventory_path}")
    print(f"data_root={args.data_root.resolve()}")
    print(f"assays={len(dev_assignments)} seeds_per_assay={len(seeds)} episodes={len(tasks)} workers={workers}")
    print(f"rounds={config['rounds']} batch_size={config['batch_size']} budget={config['rounds'] * config['batch_size']} top_q={config['top_q']}")
    print("shuffle=permutation of every assay label value across its mutation keys, separately for each seed")

    ordered_assays = sorted(results)
    assay_means: list[float] = []
    per_assay_values: list[np.ndarray] = []
    for index, assay_id in enumerate(ordered_assays):
        values = np.asarray(sorted(results[assay_id]), dtype=np.float64)
        if values.size != len(seeds):
            raise ValueError(f"{assay_id}: received {values.size} results for {len(seeds)} registered seeds")
        rng = np.random.default_rng(seed_base + index)
        draws = values[rng.integers(0, values.size, size=(bootstrap_B, values.size))].mean(axis=1)
        low, high = np.quantile(draws, (0.025, 0.975))
        mean = float(values.mean())
        assay_means.append(mean)
        per_assay_values.append(values)
        print(f"assay={assay_id} mean_EF@B={mean:.12g} ci95=[{low:.12g},{high:.12g}] null=1.0")

    rng = np.random.default_rng(seed_base)
    macro_draws = np.zeros(bootstrap_B, dtype=np.float64)
    for values in per_assay_values:
        macro_draws += values[rng.integers(0, values.size, size=(bootstrap_B, values.size))].mean(axis=1)
    macro_draws /= len(per_assay_values)
    macro_low, macro_high = np.quantile(macro_draws, (0.025, 0.975))
    print(f"unweighted_macro_mean_assay_EF@B={np.mean(assay_means):.12g} ci95_seed_bootstrap=[{macro_low:.12g},{macro_high:.12g}] null=1.0")
    print(f"bootstrap_B={bootstrap_B} bootstrap_seed_base={seed_base}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
