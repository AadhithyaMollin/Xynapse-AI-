#!/usr/bin/env python3
"""Measure v2 real-data runtime only; this script emits no evaluation metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xynapse.loop.columns import MUTATION_KEY_COLUMNS, TIER1_FEATURE_COLUMNS
from xynapse.loop.v2.acquire import propose_v2_batch
from xynapse.loop.v2.config import load_v2_config
from xynapse.loop.v2.features_v2 import build_feature_matrices, build_position_design
from xynapse.loop.v2.meta import AssayData, MetaPrior, fit_meta
from xynapse.loop.v2.runner import run_checkpointed_blocks


STRATEGIES = (
    "v2_full",
    "v2_ucb",
    "v2_no_position",
    "v2_no_meta",
    "v2_no_mixture",
)
CANDIDATES = (
    ("stability", "EA|run3_1140_0005.pdb", "ddg", "labels_ddg.parquet"),
    ("function", "PRKN_HUMAN_Clausen_2023", "score_norm", "labels_function.parquet"),
)
POOL_FEATURE_COLUMNS = tuple(dict.fromkeys(MUTATION_KEY_COLUMNS + TIER1_FEATURE_COLUMNS))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prior_payload(prior: MetaPrior) -> dict[str, object]:
    return {
        "theta": prior.theta.tolist(),
        "tau_A": prior.tau_A,
        "tau_R": prior.tau_R,
        "tau_P": prior.tau_P,
        "sigma2": prior.sigma2,
        "pi_positive": prior.pi_positive,
        "feature_names": list(prior.feature_names),
        "anchor_indices": list(prior.anchor_indices),
        "residual_indices": list(prior.residual_indices),
        "anchor_index": prior.anchor_index,
        "training_assay_ids": list(prior.training_assay_ids),
        "training_protein_ids": list(prior.training_protein_ids),
        "training_cluster_ids": list(prior.training_cluster_ids),
        "orientation_responsibilities": dict(prior.orientation_responsibilities),
        "response_standardization": {key: dict(value) for key, value in prior.response_standardization.items()},
        "log_likelihood_trace": list(prior.log_likelihood_trace),
        "jitter_records": [dict(value) for value in prior.jitter_records],
        "iterations": prior.iterations,
        "converged": prior.converged,
        "exclusion_protein_sha256": prior.exclusion_protein_sha256,
        "exclusion_cluster_sha256": prior.exclusion_cluster_sha256,
        "config_hash": prior.config_hash,
        "dataset_checksums": dict(prior.dataset_checksums),
    }


def _prior_from_payload(payload: dict[str, object]) -> MetaPrior:
    return MetaPrior(
        theta=np.asarray(payload["theta"], dtype=np.float64),
        tau_A=float(payload["tau_A"]),
        tau_R=float(payload["tau_R"]),
        tau_P=float(payload["tau_P"]),
        sigma2=float(payload["sigma2"]),
        pi_positive=float(payload["pi_positive"]),
        feature_names=tuple(payload["feature_names"]),
        anchor_indices=tuple(payload["anchor_indices"]),
        residual_indices=tuple(payload["residual_indices"]),
        anchor_index=int(payload["anchor_index"]),
        training_assay_ids=tuple(payload["training_assay_ids"]),
        training_protein_ids=tuple(payload["training_protein_ids"]),
        training_cluster_ids=tuple(payload["training_cluster_ids"]),
        orientation_responsibilities=dict(payload["orientation_responsibilities"]),
        response_standardization=dict(payload["response_standardization"]),
        log_likelihood_trace=tuple(payload["log_likelihood_trace"]),
        jitter_records=tuple(payload["jitter_records"]),
        iterations=int(payload["iterations"]),
        converged=bool(payload["converged"]),
        exclusion_protein_sha256=str(payload["exclusion_protein_sha256"]),
        exclusion_cluster_sha256=str(payload["exclusion_cluster_sha256"]),
        config_hash=payload["config_hash"],
        dataset_checksums=dict(payload["dataset_checksums"]),
    )


def _real_first_batch(block: dict[str, object]) -> dict[str, object]:
    pool = pd.DataFrame.from_records(block["pool_records"], columns=list(POOL_FEATURE_COLUMNS))
    prior = _prior_from_payload(block["prior"])
    config = block["config"]
    features = build_feature_matrices(pool, track="L")
    proposal = propose_v2_batch(
        "v2_full", pool, features, prior, [], [], "maximize", int(config["batch_size"]), config,
        assay_id=str(block["assay_id"]), condition="as_is", seed=int(config["seed_base"]), round_index=0,
    )
    selected = [
        [str(row.protein_id), int(row.position), str(row.wt), str(row.mut)]
        for row in proposal.records.itertuples(index=False)
    ]
    return {"selected_keys": selected, "query_count": len(selected)}


def _real_dev_parallel_parity(
    inventory: dict[str, object],
    datasets: dict[str, list[AssayData]],
    labels_by_target: dict[str, pd.DataFrame],
    feature_table: pd.DataFrame,
    config: dict[str, Any],
    checksums: dict[str, str],
) -> dict[str, object]:
    assay_rows = inventory["assays"]
    target_specs = {target: (value_column, label_file) for target, _, value_column, label_file in CANDIDATES}
    chosen: tuple[str, dict[str, object]] | None = None
    for target in ("stability", "function"):
        rows = [row for row in assay_rows if row["target"] == target]
        clusters = sorted(
            {str(row["cluster_id"]) for row in rows},
            key=lambda value: (hashlib.sha256(value.encode("utf-8")).hexdigest(), value),
        )
        dev_count = max(int(0.30 * len(clusters)), 1)
        dev_clusters = set(clusters[:dev_count])
        candidates = sorted(
            (row for row in rows if str(row["cluster_id"]) in dev_clusters),
            key=lambda row: str(row["assay_id"]),
        )
        if candidates:
            chosen = target, candidates[0]
            break
    if chosen is None:
        raise RuntimeError("no registered-rule D assay was available for real-data parity")
    target, assay_row = chosen
    assay_id = str(assay_row["protein_id"])
    value_column, _ = target_specs[target]
    assay, pool = _build_assay_data(
        target,
        assay_id,
        labels_by_target[target],
        feature_table,
        value_column,
        ell=int(config["strategy_defaults"]["ell"]),
    )
    donors = [item for item in datasets[target] if item.protein_id != assay.protein_id and item.cluster_id != assay.cluster_id]
    prior = fit_meta(
        donors,
        exclude_proteins={assay.protein_id},
        exclude_clusters={assay.cluster_id},
        em_max_iter=int(config["em"]["max_iter"]),
        em_tol=float(config["em"]["tol"]),
        config_hash=_sha256(ROOT / "configs/loop_v2.yaml"),
        dataset_checksums=checksums,
    )
    pool_records = json.loads(pool.loc[:, list(POOL_FEATURE_COLUMNS)].to_json(orient="records", double_precision=15))
    block = {
        "block_id": "real-dev-first-batch",
        "assay_id": assay_id,
        "pool_records": pool_records,
        "prior": _prior_payload(prior),
        "config": config,
    }
    provenance = {
        "data_origin": "REAL",
        "dataset_checksums": checksums,
        "config_sha256": _sha256(ROOT / "configs/loop_v2.yaml"),
        "stage": "D timing parity only",
        "assay_id": assay_id,
        "excluded_protein_sha256": prior.exclusion_protein_sha256,
        "excluded_cluster_sha256": prior.exclusion_cluster_sha256,
    }
    with tempfile.TemporaryDirectory(prefix="loop-v2-real-parity-") as temp_root:
        root = Path(temp_root)
        serial = run_checkpointed_blocks(
            [block], _real_first_batch, checkpoint_dir=root / "serial",
            provenance=provenance, max_workers=1,
        )[0]
        parallel = run_checkpointed_blocks(
            [block], _real_first_batch, checkpoint_dir=root / "parallel",
            provenance=provenance, max_workers=min(2, max((os.cpu_count() or 1) - 2, 1)),
        )[0]
        serial_bytes = Path(serial.checkpoint_path).read_bytes()
        parallel_bytes = Path(parallel.checkpoint_path).read_bytes()
        if serial_bytes != parallel_bytes or serial.result != parallel.result:
            raise RuntimeError("serial and parallel real-D proposal outputs are not byte-identical")
    return {
        "data_origin": "REAL",
        "assay_id": assay_id,
        "target": target,
        "pool_rows": len(pool),
        "query_count": int(serial.result["query_count"]),
        "serial_parallel_byte_identical": True,
        "checkpoint_sha256": hashlib.sha256(serial_bytes).hexdigest(),
        "exclusion_protein_sha256": prior.exclusion_protein_sha256,
        "exclusion_cluster_sha256": prior.exclusion_cluster_sha256,
        "evaluation_metrics_computed": [],
    }


def _build_assay_data(
    target: str,
    protein_id: str,
    labels: pd.DataFrame,
    features: pd.DataFrame,
    value_column: str,
    *,
    ell: int,
) -> tuple[AssayData, pd.DataFrame]:
    local_labels = labels.loc[labels["protein_id"].astype(str) == protein_id].copy()
    if local_labels.empty:
        raise RuntimeError(f"no training labels found for {target}/{protein_id}")
    if set(local_labels["split_id"].astype(str)) != {"train"}:
        raise RuntimeError(f"{target}/{protein_id} is not exclusively in split_id=train")
    cluster_ids = sorted(local_labels["cluster_id"].astype(str).unique())
    if len(cluster_ids) != 1:
        raise RuntimeError(f"{target}/{protein_id} has {len(cluster_ids)} cluster ids")
    join_keys = list(MUTATION_KEY_COLUMNS)
    local_features = features.loc[features["protein_id"].astype(str) == protein_id]
    pool = local_features.merge(
        local_labels[join_keys + [value_column]],
        on=join_keys,
        how="inner",
        validate="one_to_one",
        sort=False,
    )
    if pool.empty or pool.duplicated(join_keys).any():
        raise RuntimeError(f"{target}/{protein_id} scored/labelled intersection is empty or non-unique")

    matrices = build_feature_matrices(pool, track="L")
    position = build_position_design(matrices.positions, ell=ell)
    values = pd.to_numeric(pool[value_column], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise RuntimeError(f"{target}/{protein_id} has non-finite label values")
    record = AssayData(
        assay_id=protein_id,
        protein_id=protein_id,
        cluster_id=cluster_ids[0],
        X=matrices.X,
        Z=position.matrix,
        y=values,
        feature_names=matrices.feature_names,
        anchor_indices=matrices.anchor_indices,
        residual_indices=matrices.residual_indices,
    )
    return record, pool


def _episode_time(
    assay_id: str,
    pool: pd.DataFrame,
    prior: MetaPrior,
    config: dict[str, Any],
    strategy: str,
    *,
    seed: int,
) -> dict[str, object]:
    features = build_feature_matrices(pool, track="L")
    keys = features.row_keys
    labels_by_key = {
        tuple(row[:4]): float(row[4])
        for row in pool.loc[:, list(MUTATION_KEY_COLUMNS) + ["__loop_value"]].itertuples(index=False, name=None)
    }
    history_keys: list[tuple[str, int, str, str]] = []
    history_values: list[float] = []
    batch_size = int(config["batch_size"])
    rounds = int(config["rounds"])
    start = time.perf_counter()
    for round_index in range(rounds):
        proposal = propose_v2_batch(
            strategy,
            pool.loc[:, list(POOL_FEATURE_COLUMNS)].reset_index(drop=True),
            features,
            prior,
            history_keys,
            history_values,
            "maximize",
            batch_size,
            config,
            assay_id=assay_id,
            condition="as_is",
            seed=seed,
            round_index=round_index,
        )
        batch = [
            (str(row.protein_id), int(row.position), str(row.wt), str(row.mut))
            for row in proposal.records.itertuples(index=False)
        ]
        if len(batch) != min(batch_size, len(keys) - len(history_keys)):
            raise RuntimeError(f"timing episode {assay_id}/{strategy} returned a malformed batch")
        if set(batch).intersection(history_keys):
            raise RuntimeError(f"timing episode {assay_id}/{strategy} selected a duplicate")
        history_keys.extend(batch)
        history_values.extend(labels_by_key[key] for key in batch)
    elapsed = time.perf_counter() - start
    return {
        "assay_id": assay_id,
        "strategy": strategy,
        "seconds": elapsed,
        "rounds": rounds,
        "queries": len(history_keys),
        "pool_rows": len(pool),
    }


def run(data_root: Path, report_path: Path, *, meta_assay_limit: int | None = None) -> dict[str, object]:
    data_root = data_root.resolve()
    processed = data_root / "processed"
    inventory_path = ROOT / "docs/loop/v2/DATA_INVENTORY_V2.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    expected_hashes = inventory["dataset_checksums"]
    source_paths = {
        "processed/features_tier1.parquet": processed / "features_tier1.parquet",
        "processed/labels_ddg.parquet": processed / "labels_ddg.parquet",
        "processed/labels_function.parquet": processed / "labels_function.parquet",
    }
    checksums = {name: _sha256(path) for name, path in source_paths.items()}
    for name, digest in checksums.items():
        if expected_hashes.get(name) != digest:
            raise RuntimeError(f"source checksum mismatch for {name}: expected inventory value differs")
    print("input hashes verified against DATA_INVENTORY_V2.json", flush=True)

    v2_config_path = ROOT / "configs/loop_v2.yaml"
    config = load_v2_config(v2_config_path)

    feature_table = pd.read_parquet(source_paths["processed/features_tier1.parquet"])
    feature_table = feature_table.loc[:, list(POOL_FEATURE_COLUMNS)]
    inventory_rows = {record["protein_id"]: record for record in inventory["assays"]}

    datasets: dict[str, list[AssayData]] = {"stability": [], "function": []}
    target_labels: dict[str, pd.DataFrame] = {}

    for target, _, value_column, label_file in CANDIDATES:
        label_path = processed / label_file
        labels = pd.read_parquet(label_path)
        labels = labels.loc[labels["split_id"].astype(str) == "train"].copy()
        target_labels[target] = labels
        for protein_id in sorted(labels["protein_id"].astype(str).unique()):
            record = inventory_rows.get(protein_id)
            if record is None or record.get("target") != target:
                continue
            assay, _ = _build_assay_data(
                target,
                protein_id,
                labels,
                feature_table,
                value_column,
                ell=int(config["strategy_defaults"]["ell"]),
            )
            if len(assay.y) != int(record["n_intersection"]):
                raise RuntimeError(
                    f"{target}/{protein_id} intersection mismatch: {len(assay.y)} != {record['n_intersection']}"
                )
            datasets[target].append(assay)
        print(f"prepared {len(datasets[target])} real training assays for {target}", flush=True)

    timings: list[dict[str, object]] = []
    meta_timings: list[dict[str, object]] = []
    for target, protein_id, value_column, label_file in CANDIDATES:
        assay_record = inventory_rows.get(protein_id)
        if assay_record is None:
            raise RuntimeError(f"timing target {protein_id} is absent from V1 inventory")
        labels = target_labels[target]
        timing_assay, timing_pool = _build_assay_data(
            target, protein_id, labels, feature_table, value_column,
            ell=int(config["strategy_defaults"]["ell"]),
        )
        donors = [item for item in datasets[target] if item.protein_id != protein_id and item.cluster_id != timing_assay.cluster_id]
        if meta_assay_limit is not None:
            if type(meta_assay_limit) is not int or meta_assay_limit < 1:
                raise RuntimeError("meta_assay_limit must be a positive integer")
            donors = donors[:meta_assay_limit]
        if not donors:
            raise RuntimeError(f"no leakage-safe timing meta-training assays for {target}/{protein_id}")
        print(f"fitting real {target} timing prior from {len(donors)} non-target training assays", flush=True)
        start = time.perf_counter()
        prior = fit_meta(
            donors,
            exclude_proteins={timing_assay.protein_id},
            exclude_clusters={timing_assay.cluster_id},
            em_max_iter=int(config["em"]["max_iter"]),
            em_tol=float(config["em"]["tol"]),
            config_hash=_sha256(v2_config_path),
            dataset_checksums=checksums,
        )
        fit_seconds = time.perf_counter() - start
        meta_timings.append({
            "target": target,
            "evaluated_assay_id": protein_id,
            "training_assay_count": len(prior.training_assay_ids),
            "seconds": fit_seconds,
            "iterations": prior.iterations,
            "converged": prior.converged,
            "excluded_protein_sha256": prior.exclusion_protein_sha256,
            "excluded_cluster_sha256": prior.exclusion_cluster_sha256,
        })
        print(f"meta fit {target}: {fit_seconds:.3f}s ({prior.iterations} EM iterations)", flush=True)
        value_map = {
            (str(row.protein_id), int(row.position), str(row.wt), str(row.mut)): float(getattr(row, value_column))
            for row in timing_pool.itertuples(index=False)
        }
        timing_pool = timing_pool.copy()
        timing_pool["__loop_value"] = [
            value_map[(str(row.protein_id), int(row.position), str(row.wt), str(row.mut))]
            for row in timing_pool.itertuples(index=False)
        ]
        for strategy in STRATEGIES:
            result = _episode_time(
                protein_id,
                timing_pool,
                prior,
                config,
                strategy,
                seed=int(config["seed_base"]),
            )
            result["target"] = target
            timings.append(result)
            print(f"episode {target}/{strategy}: {float(result['seconds']):.3f}s", flush=True)

    parity = _real_dev_parallel_parity(inventory, datasets, target_labels, feature_table, config, checksums)
    print(f"real D serial/parallel parity: {parity['assay_id']} byte-identical", flush=True)
    memory_bytes = None
    if sys.platform == "darwin":
        memory = subprocess.run(["sysctl", "-n", "hw.memsize"], check=True, capture_output=True, text=True)
        memory_bytes = int(memory.stdout.strip())
    output: dict[str, object] = {
        "schema_version": 1,
        "data_origin": "REAL",
        "purpose": "timing_only_no_evaluation_metrics",
        "dataset_ids": sorted(checksums),
        "dataset_checksums": checksums,
        "config_sha256": _sha256(v2_config_path),
        "data_root": str(data_root),
        "machine": {
            "os": platform.platform(),
            "architecture": platform.machine(),
            "cpu_count": os.cpu_count(),
            "memory_bytes": memory_bytes,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "serial_parallel_real_D_parity": parity,
        "meta_assay_limit": meta_assay_limit,
        "meta_fit_timings": meta_timings,
        "episode_timings": timings,
        "metrics_computed": [],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(output, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    tmp = report_path.with_suffix(report_path.suffix + ".tmp")
    tmp.write_bytes(encoded)
    os.replace(tmp, report_path)
    print(f"wrote timing-only artifact: {report_path}", flush=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Verified XYNAPSE_DATA_ROOT")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/loop/v2/timing_v4.json",
        help="Timing-only REAL JSON destination",
    )
    parser.add_argument(
        "--meta-assay-limit", type=int, default=None,
        help="Optional deterministic cap for a preliminary real-data meta-fit timing profile",
    )
    args = parser.parse_args()
    run(args.data_root, args.output, meta_assay_limit=args.meta_assay_limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
