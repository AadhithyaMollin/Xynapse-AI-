#!/usr/bin/env python3
"""Run the preregistered D-only v2 tuning stage."""
from __future__ import annotations

import argparse
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping
from urllib.parse import quote

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from scripts.loop_v2_timing import (  # noqa: E402
    CANDIDATES,
    POOL_FEATURE_COLUMNS,
    _build_assay_data,
    _sha256,
)
from xynapse.loop.config import load_config as load_v1_config  # noqa: E402
from xynapse.loop.metrics import enrichment_factor_vectorized, top_q_keys  # noqa: E402
from xynapse.loop.v2.config import load_v2_config  # noqa: E402
from xynapse.loop.v2.meta import AssayData, MetaPrior, fit_meta  # noqa: E402
from xynapse.loop.v2.runner import run_checkpointed_blocks  # noqa: E402
from xynapse.loop.v2.sim import V2Assay, simulate_v2_episode  # noqa: E402


INVENTORY_PATH = ROOT / "docs/loop/v2/DATA_INVENTORY_V2.json"
REGISTRATION_PATH = ROOT / "reports/loop/v2/preregistration_v2.json"
COMPUTE_PLAN_PATH = ROOT / "reports/loop/v2/compute_plan_v4.json"
CONFIG_PATH = ROOT / "configs/loop_v2.yaml"
DEFAULT_OUTPUT = ROOT / "reports/loop/v2"
GRID_KEYS = ("ts_scale", "ell", "position_cap", "prior_tempering")
SOURCE_FILES = (
    "scripts/loop_v2_dev_tune.py",
    "src/xynapse/loop/v2/acquire.py",
    "src/xynapse/loop/v2/calibrate.py",
    "src/xynapse/loop/v2/config.py",
    "src/xynapse/loop/v2/features_v2.py",
    "src/xynapse/loop/v2/meta.py",
    "src/xynapse/loop/v2/posterior.py",
    "src/xynapse/loop/v2/runner.py",
    "src/xynapse/loop/v2/sim.py",
    "src/xynapse/loop/v2/strategies.py",
    "src/xynapse/loop/acquire.py",
    "src/xynapse/loop/columns.py",
    "src/xynapse/loop/config.py",
    "src/xynapse/loop/metrics.py",
    "src/xynapse/loop/model.py",
    "src/xynapse/loop/oracle.py",
    "src/xynapse/loop/schema.py",
    "configs/loop.yaml",
)


class DevTuneError(ValueError):
    """Raised when D-only tuning inputs violate the preregistered contract."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DevTuneError(f"{path}: cannot read JSON input: {exc}") from exc
    if not isinstance(value, dict):
        raise DevTuneError(f"{path}: expected a JSON object")
    return value


def _canonical_json(value: Any) -> bytes:
    try:
        return json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise DevTuneError(f"result is not finite JSON: {exc}") from exc


def _source_checksums() -> dict[str, str]:
    return {
        relative: _sha256(ROOT / relative)
        for relative in SOURCE_FILES
    }


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False,
    ).encode("utf-8") + b"\n"
    if len(encoded) > 5 * 1024 * 1024:
        raise DevTuneError(f"JSON artifact exceeds the 5 MB limit: {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(encoded)
    os.replace(temporary, path)


def _git(*args: str) -> str:
    try:
        result = subprocess.run(
            ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise DevTuneError(f"git {' '.join(args)} failed: {exc}") from exc
    return result.stdout.strip()


def _require_committed_preregistration(registration: Mapping[str, Any]) -> str:
    commit = registration.get("preregistration_commit")
    if not isinstance(commit, str) or len(commit) != 40:
        raise DevTuneError(
            "R16: amended pre-registration has no recorded source commit; "
            "commit it and record its full SHA before computing any result"
        )
    try:
        int(commit, 16)
    except ValueError as exc:
        raise DevTuneError("R16: preregistration_commit is not a full SHA-1") from exc
    head = _git("rev-parse", "HEAD")
    try:
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, head],
            cwd=ROOT, check=True, capture_output=True, text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise DevTuneError(
            f"R16: preregistration source {commit} is not an ancestor of HEAD {head}"
        ) from exc
    if registration.get("data_origin") != "REAL":
        raise DevTuneError("R8: preregistration must declare data_origin REAL")
    status = registration.get("status")
    if not isinstance(status, str) or not status.startswith("pre-registration amendment"):
        raise DevTuneError("expected the amended, pre-result registration")
    if _git("branch", "--show-current") == "main":
        raise DevTuneError("R4: do not run the V2 evaluation from main")
    for path in (
        "configs/loop_v2.yaml",
        "docs/loop/PREREG_V2.md",
        "reports/loop/v2/preregistration_v2.json",
        *SOURCE_FILES,
    ):
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", path],
            cwd=ROOT, capture_output=True, text=True,
        )
        if tracked.returncode != 0:
            raise DevTuneError(f"V5: required source file is not committed: {path}")
        try:
            subprocess.run(
                ["git", "diff", "--quiet", "HEAD", "--", path],
                cwd=ROOT, check=True, capture_output=True, text=True,
            )
        except subprocess.CalledProcessError as exc:
            raise DevTuneError(
                f"R16: registered input {path} has uncommitted changes"
            ) from exc
    return commit


def _normalized_enrichment(
    hits: int, query_count: int, top_q_count: int, q: float,
) -> tuple[float, float, float]:
    if type(hits) is not int or type(query_count) is not int or type(top_q_count) is not int:
        raise DevTuneError("hits, query_count, and top_q_count must be integers")
    if (
        query_count < 1 or top_q_count < 1
        or not 0 <= hits <= min(query_count, top_q_count)
    ):
        raise DevTuneError("invalid EF inputs: require a non-empty query and top-q pool")
    if not np.isfinite(q) or not 0.0 < float(q) < 1.0:
        raise DevTuneError("q must be finite and between zero and one")
    ef = (hits / query_count) / float(q)
    ceiling = min(top_q_count, query_count) / (query_count * float(q))
    return float(ef), float(ceiling), float(ef / ceiling)


def _objective_for_target(target: str, v1_config: Mapping[str, Any]) -> str:
    objectives = {
        str(row["objective"])
        for section in v1_config["proteins"].values()
        for row in section
        if row["target"] == target
    }
    if len(objectives) != 1 or next(iter(objectives), None) not in {"maximize", "minimize"}:
        raise DevTuneError(f"V1 configuration does not define one objective for {target}")
    return objectives.pop()


def _one_at_a_time_configs(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    defaults = config["strategy_defaults"]
    grid = config["evaluation"]["dev_grid"]
    configs: list[dict[str, Any]] = []
    for key in GRID_KEYS:
        for value in grid[key]:
            if value == defaults[key]:
                config_id = "default"
            else:
                token = str(value).replace(".", "p")
                config_id = f"{key}-{token}"
            if any(item["config_id"] == config_id for item in configs):
                continue
            params = {name: defaults[name] for name in GRID_KEYS}
            params[key] = value
            configs.append({"config_id": config_id, "params": params})
    if len(configs) != 1 + sum(len(grid[key]) - 1 for key in GRID_KEYS):
        raise DevTuneError("one-at-a-time grid does not match the preregistered size")
    if len(configs) + 1 > 10:
        raise DevTuneError("registered tuning grid exceeds ten configurations")
    return configs


def _axis_winners(
    configs: list[Mapping[str, Any]],
    score_by_config: Mapping[str, float],
    defaults: Mapping[str, Any],
) -> dict[str, Any]:
    winners: dict[str, Any] = {}
    for key in GRID_KEYS:
        candidates = [
            item for item in configs
            if sum(item["params"][axis] != defaults[axis] for axis in GRID_KEYS) <= 1
        ]
        candidates = [
            item for item in candidates
            if all(item["params"][axis] == defaults[axis] for axis in GRID_KEYS if axis != key)
        ]
        winner = max(
            candidates,
            key=lambda item: (
                float(score_by_config[item["config_id"]]),
                item["params"][key] == defaults[key],
                str(item["config_id"]),
            ),
        )
        winners[key] = winner["params"][key]
    return winners


def _combine_config(params: Mapping[str, Any]) -> dict[str, Any]:
    return {"config_id": "combined", "params": {key: params[key] for key in GRID_KEYS}}


@lru_cache(maxsize=1)
def _load_training_data(
    data_root_string: str, ell: int,
) -> tuple[dict[str, dict[str, tuple[AssayData, pd.DataFrame, str]]], dict[str, str]]:
    data_root = Path(data_root_string).resolve()
    processed = data_root / "processed"
    if not data_root.is_dir() or not processed.is_dir():
        raise DevTuneError(f"{data_root}: data root must contain processed/")
    inventory = _read_json(INVENTORY_PATH)
    checksums = {
        "processed/features_tier1.parquet": _sha256(processed / "features_tier1.parquet"),
        "processed/labels_ddg.parquet": _sha256(processed / "labels_ddg.parquet"),
        "processed/labels_function.parquet": _sha256(processed / "labels_function.parquet"),
    }
    if checksums != inventory.get("dataset_checksums"):
        raise DevTuneError("R8: training input hashes differ from the committed v2 inventory")

    feature_table = pd.read_parquet(processed / "features_tier1.parquet")
    feature_table = feature_table.loc[:, list(POOL_FEATURE_COLUMNS)]
    inventory_rows = {row["protein_id"]: row for row in inventory["assays"]}
    datasets: dict[str, dict[str, tuple[AssayData, pd.DataFrame, str]]] = {
        "stability": {},
        "function": {},
    }
    for target, _, value_column, label_filename in CANDIDATES:
        labels = pd.read_parquet(processed / label_filename)
        labels = labels.loc[labels["split_id"].astype(str) == "train"].copy()
        for protein_id in sorted(labels["protein_id"].astype(str).unique()):
            row = inventory_rows.get(protein_id)
            if row is None or row.get("target") != target:
                continue
            if int(row.get("n_wt_mismatches", -1)) != 0:
                raise DevTuneError(
                    f"{target}/{protein_id}: inventory reports WT mismatches; inspect row-level integrity"
                )
            assay, pool = _build_assay_data(
                target, protein_id, labels, feature_table, value_column, ell=ell,
            )
            if len(assay.y) != int(row["n_intersection"]):
                raise DevTuneError(
                    f"{target}/{protein_id}: scored/labelled intersection does not match inventory"
                )
            datasets[target][protein_id] = (assay, pool, value_column)
    return datasets, checksums


def _episode_nef(
    episode: Mapping[str, Any], labels: Mapping[tuple[str, int, str, str], float],
    q: float, objective: str,
) -> dict[str, float | int]:
    metrics = episode["metrics"]
    pool = episode["pool"]
    keys = tuple(sorted(labels))
    values = np.asarray([labels[key] for key in keys], dtype=np.float64)
    top_keys = top_q_keys(keys, values, q, objective)
    queried = [
        tuple(key)
        for round_record in episode["rounds"]
        for key in round_record["batch_keys"]
    ]
    if len(queried) != int(metrics["n_queried"]):
        raise DevTuneError("independent EF check: saved query keys do not match n_queried")
    top_set = set(top_keys)
    hits = sum(key in top_set for key in queried)
    if hits != int(metrics["hits_in_top_q"]):
        raise DevTuneError("independent hit count does not match the saved episode")
    independent_ef = enrichment_factor_vectorized(queried, top_keys, q)
    if not np.isclose(independent_ef, float(metrics["EF@B"]), rtol=0.0, atol=1e-12):
        raise DevTuneError(
            f"independent EF check differs: {independent_ef} != {metrics['EF@B']}"
        )
    if len(top_keys) != int(pool["top_q_count"]):
        raise DevTuneError("independent top-q check does not match the saved episode")
    _, ceiling, nef = _normalized_enrichment(
        hits, len(queried), len(top_keys), q,
    )
    return {
        "EF@B": independent_ef,
        "EF_ceiling": ceiling,
        "NEF@B": nef,
        "effective_budget": int(metrics["n_queried"]),
    }


def _select_donors(
    target_data: Mapping[str, tuple[AssayData, pd.DataFrame, str]],
    assignments: Mapping[str, str],
    evaluated: AssayData,
) -> list[AssayData]:
    donors = [
        item[0] for protein_id, item in target_data.items()
        if assignments.get(protein_id) == "D"
        and item[0].protein_id != evaluated.protein_id
        and item[0].cluster_id != evaluated.cluster_id
    ]
    if not donors:
        raise DevTuneError(
            f"R15: no D-only donors remain for {evaluated.assay_id}"
        )
    if any(
        assay.protein_id == evaluated.protein_id
        or assay.cluster_id == evaluated.cluster_id
        for assay in donors
    ):
        raise DevTuneError(
            f"R15: D donor set contains evaluated protein/cluster for {evaluated.assay_id}"
        )
    return donors


def _run_dev_block(block: Mapping[str, Any]) -> Mapping[str, Any]:
    data, checksums = _load_training_data(
        str(block["data_root"]), int(block["params"]["ell"]),
    )
    target = str(block["target"])
    assay_id = str(block["assay_id"])
    assay_data, full_pool, value_column = data[target][assay_id]
    donors = _select_donors(
        data[target], block["assay_assignments"][target], assay_data,
    )
    prior = fit_meta(
        donors,
        exclude_proteins={assay_data.protein_id},
        exclude_clusters={assay_data.cluster_id},
        em_max_iter=int(block["base_config"]["em"]["max_iter"]),
        em_tol=float(block["base_config"]["em"]["tol"]),
        config_hash=hashlib.sha256(_canonical_json({
            "base_config_sha256": block["config_sha256"],
            "candidate_params": block["params"],
        })).hexdigest(),
        dataset_checksums=checksums,
    )
    if not prior.converged:
        raise DevTuneError(f"meta-prior did not converge for D assay {target}/{assay_id}")
    if assay_data.protein_id in prior.training_protein_ids or assay_data.cluster_id in prior.training_cluster_ids:
        raise DevTuneError(f"R15: D prior includes evaluated protein/cluster for {assay_id}")

    config = deepcopy(block["base_config"])
    config["strategy_defaults"].update(block["params"])
    candidate_pool = full_pool.loc[:, list(POOL_FEATURE_COLUMNS)].reset_index(drop=True)
    labels = {
        (str(row.protein_id), int(row.position), str(row.wt), str(row.mut)): float(
            getattr(row, value_column)
        )
        for row in full_pool.itertuples(index=False)
    }
    v1_config = load_v1_config()
    objective = _objective_for_target(target, v1_config)
    assay = V2Assay(
        assay_id=assay_data.assay_id,
        target=target,
        protein_id=assay_data.protein_id,
        cluster_id=assay_data.cluster_id,
        objective=objective,
        candidate_pool=candidate_pool,
        track="L",
        data_origin="REAL",
        dataset_ids=(f"{target}:{assay_id}",),
        dataset_checksums=checksums,
    )
    results: list[dict[str, Any]] = []
    for seed in block["seeds"]:
        episode = simulate_v2_episode(
            assay,
            "v2_full",
            prior,
            config,
            seed=int(seed),
            condition="as_is",
            evaluation_labels=labels,
            v1_config=v1_config,
        )
        results.append({
            "seed": int(seed),
            "metrics": _episode_nef(
                episode, labels, float(config["top_q"]), objective,
            ),
            "episode": episode,
        })
    return {
        "target": target,
        "assay_id": assay_id,
        "cluster_id": assay_data.cluster_id,
        "config_id": str(block["config_id"]),
        "params": dict(block["params"]),
        "source_artifact_checksums": dict(block["source_artifact_checksums"]),
        "prior_training_assay_ids": list(prior.training_assay_ids),
        "exclusion_set_hashes": {
            "proteins_sha256": prior.exclusion_protein_sha256,
            "clusters_sha256": prior.exclusion_cluster_sha256,
        },
        "episodes": results,
    }


def _persist_episode_files(
    rows: list[dict[str, Any]], output_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    compact_rows: list[dict[str, Any]] = []
    episode_manifest: list[dict[str, Any]] = []
    episodes_root = output_dir / "episodes" / "dev"
    for row in rows:
        compact = {key: value for key, value in row.items() if key != "episodes"}
        summaries = []
        for item in row["episodes"]:
            episode = item["episode"]
            path = (
                episodes_root
                / str(row["config_id"])
                / str(row["target"])
                / quote(str(row["assay_id"]), safe="-_.")
                / f"seed-{int(item['seed'])}.json"
            )
            _atomic_json(path, {
                "schema_version": 1,
                "data_origin": "REAL",
                "dataset_ids": episode["dataset_ids"],
                "dataset_checksums": episode["dataset_checksums"],
                "source_artifact_checksums": row["source_artifact_checksums"],
                "stage": "D-only dev tuning",
                "config_id": row["config_id"],
                "seed": int(item["seed"]),
                "metrics": item["metrics"],
                "episode": episode,
            })
            relative_path = (
                path.relative_to(ROOT).as_posix()
                if path.is_relative_to(ROOT) else str(path)
            )
            digest = _sha256(path)
            summaries.append({
                "seed": int(item["seed"]),
                "metrics": item["metrics"],
                "path": relative_path,
                "sha256": digest,
            })
            episode_manifest.append({
                "target": row["target"],
                "assay_id": row["assay_id"],
                "config_id": row["config_id"],
                "seed": int(item["seed"]),
                "path": relative_path,
                "sha256": digest,
            })
        compact["episodes"] = summaries
        compact_rows.append(compact)
    return compact_rows, episode_manifest


def run(data_root: Path, output_dir: Path, *, workers: int | None = None) -> dict[str, Any]:
    registration = _read_json(REGISTRATION_PATH)
    prereg_sha = _require_committed_preregistration(registration)
    if (output_dir / "dev_tuning.json").exists() or (output_dir / "frozen_v2_params.json").exists():
        raise DevTuneError("D tuning artifacts already exist; refuse to overwrite a registered run")
    base_config = load_v2_config(CONFIG_PATH)
    inventory = _read_json(INVENTORY_PATH)
    compute_plan = _read_json(COMPUTE_PLAN_PATH)
    data_root = data_root.resolve()
    if not (data_root / "processed").is_dir():
        raise DevTuneError(f"{data_root}: data root must contain processed/")
    candidate_configs = _one_at_a_time_configs(base_config)
    assignments = registration["assay_assignments"]
    if assignments != base_config["assays"]:
        raise DevTuneError("registered D/C assignments differ from loop_v2.yaml")
    inventory_assays = {
        target: {
            str(row["assay_id"])
            for row in inventory["assays"]
            if row["target"] == target
        }
        for target in ("stability", "function")
    }
    if any(set(assignments[target]) != inventory_assays[target] for target in inventory_assays):
        raise DevTuneError("registered assay assignments do not match the verified inventory")
    config_sha = _sha256(CONFIG_PATH)
    source_checksums = _source_checksums()
    input_checksums = inventory["dataset_checksums"]
    seeds = [
        int(base_config["seed_base"]) + index
        for index in range(int(base_config["evaluation"]["n_seeds_dev"]))
    ]
    blocks: list[dict[str, Any]] = []
    for candidate in candidate_configs:
        for target in ("stability", "function"):
            for assay_id, stage in sorted(assignments[target].items()):
                if stage != "D":
                    continue
                block_id = "dev-" + quote(
                    f"{candidate['config_id']}-{target}-{assay_id}", safe="-_."
                )
                blocks.append({
                    "block_id": block_id,
                    "stage": "D",
                    "config_id": candidate["config_id"],
                    "params": candidate["params"],
                    "target": target,
                    "assay_id": assay_id,
                    "assay_assignments": assignments,
                    "data_root": str(data_root),
                    "base_config": base_config,
                    "config_sha256": config_sha,
                    "source_artifact_checksums": source_checksums,
                    "seeds": seeds,
                })

    worker_count = int(workers if workers is not None else compute_plan["workers"])
    if worker_count > int(compute_plan["workers"]):
        raise DevTuneError("workers cannot exceed the preregistered compute-plan limit")
    provenance = {
        "data_origin": "REAL",
        "stage": "D-only dev tuning",
        "preregistration_sha": prereg_sha,
        "config_sha256": config_sha,
        "source_artifact_checksums": source_checksums,
        "dataset_checksums": input_checksums,
        "assay_assignment_sha256": hashlib.sha256(_canonical_json(assignments)).hexdigest(),
        "candidate_configs": candidate_configs,
        "seeds": seeds,
    }
    checkpoint_dir = output_dir / "checkpoints" / "dev"
    block_results = run_checkpointed_blocks(
        blocks,
        _run_dev_block,
        checkpoint_dir=checkpoint_dir,
        provenance=provenance,
        max_workers=worker_count,
    )
    rows = [dict(result.result) for result in block_results]
    score_by_config: dict[str, float] = {}
    for candidate in candidate_configs:
        matching = [row for row in rows if row["config_id"] == candidate["config_id"]]
        per_assay = []
        for row in matching:
            seed_scores = [float(item["metrics"]["NEF@B"]) for item in row["episodes"]]
            per_assay.append(float(np.mean(seed_scores)))
        if not per_assay:
            raise DevTuneError(f"no D results were produced for {candidate['config_id']}")
        score_by_config[candidate["config_id"]] = float(np.mean(per_assay))
    winners = _axis_winners(
        candidate_configs, score_by_config, base_config["strategy_defaults"],
    )
    combined = _combine_config(winners)
    combined_blocks = []
    for target in ("stability", "function"):
        for assay_id, stage in sorted(assignments[target].items()):
            if stage != "D":
                continue
            block_id = "dev-" + quote(f"combined-{target}-{assay_id}", safe="-_.")
            combined_blocks.append({
                "block_id": block_id,
                "stage": "D",
                "config_id": combined["config_id"],
                "params": combined["params"],
                "target": target,
                "assay_id": assay_id,
                "assay_assignments": assignments,
                "data_root": str(data_root),
                "base_config": base_config,
                "config_sha256": config_sha,
                "source_artifact_checksums": source_checksums,
                "seeds": seeds,
            })
    combined_results = run_checkpointed_blocks(
        combined_blocks,
        _run_dev_block,
        checkpoint_dir=checkpoint_dir,
        provenance={
            **provenance,
            "candidate_configs": [combined],
            "axis_winners": winners,
        },
        max_workers=worker_count,
    )
    rows.extend(dict(result.result) for result in combined_results)
    combined_scores = [
        float(np.mean([item["metrics"]["NEF@B"] for item in row["episodes"]]))
        for row in rows if row["config_id"] == "combined"
    ]
    if not combined_scores:
        raise DevTuneError("combined winning-axes configuration produced no D results")
    all_scores = dict(score_by_config)
    all_scores["combined"] = float(np.mean(combined_scores))
    compact_rows, episode_manifest = _persist_episode_files(rows, output_dir)
    dev_artifact = {
        "schema_version": 1,
        "data_origin": "REAL",
        "stage": "D-only dev tuning",
        "exploratory": False,
        "dataset_ids": inventory["dataset_ids"],
        "dataset_checksums": input_checksums,
        "config_sha256": config_sha,
        "source_artifact_checksums": source_checksums,
        "preregistration_sha": prereg_sha,
        "worker_count": worker_count,
        "seed_values": seeds,
        "axis_winners": winners,
        "mean_assay_normalized_enrichment": all_scores,
        "episode_manifest": episode_manifest,
        "blocks": compact_rows,
    }
    _atomic_json(output_dir / "dev_tuning.json", dev_artifact)
    frozen = {
        "schema_version": 1,
        "data_origin": "REAL",
        "selected_params": combined["params"],
        "selection_rule": "one-at-a-time D mean normalized EF@B; per-axis ties prefer the registered default",
        "axis_winners": winners,
        "combined_mean_assay_normalized_enrichment": all_scores["combined"],
        "candidate_mean_assay_normalized_enrichment": score_by_config,
        "dataset_ids": inventory["dataset_ids"],
        "dataset_checksums": input_checksums,
        "config_sha256": config_sha,
        "source_artifact_checksums": source_checksums,
        "preregistration_sha": prereg_sha,
        "dev_tuning_sha256": _sha256(output_dir / "dev_tuning.json"),
    }
    _atomic_json(output_dir / "frozen_v2_params.json", frozen)
    return dev_artifact


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    result = run(args.data_root, args.output_dir, workers=args.workers)
    print(json.dumps({
        "stage": result["stage"],
        "assay_count": len(result["blocks"]),
        "config_count": len(result["mean_assay_normalized_enrichment"]),
        "data_origin": result["data_origin"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
