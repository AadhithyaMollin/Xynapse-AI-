#!/usr/bin/env python3
"""Run preregistered Lab Loop episodes on verified real assay data only."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xynapse.loop.acquire import STRATEGY_REGISTRY
from xynapse.loop.config import load_config
from xynapse.loop.features import FeatureTransformer
from xynapse.loop.io import CandidateLoadError, load_candidates
from xynapse.loop.metrics import aggregate_episode_metrics
from xynapse.loop.schema import MutationKey, parse_mutation
from xynapse.loop.sim import SimulationError, simulate_episode


class RealBenchmarkError(ValueError):
    """Real benchmark inputs are absent, unverified, or outside preregistration."""


@dataclass(frozen=True)
class RealAssay:
    assay_id: str
    target: str
    candidate_pool: pd.DataFrame
    feature_matrix: np.ndarray
    feature_names: tuple[str, ...]
    anchor_values: np.ndarray
    labels: dict[tuple[str, int, str, str], float]
    data_origin: str
    dataset_ids: tuple[str, ...]
    dataset_checksums: dict[str, str]


def _sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise RealBenchmarkError(f"{path}: cannot hash required real-data file: {exc}") from exc
    return digest.hexdigest()


def _read_inventory(path: Path) -> dict[str, Any]:
    try:
        inventory = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RealBenchmarkError(f"{path}: cannot read real-data inventory JSON: {exc}") from exc
    if not isinstance(inventory, dict) or inventory.get("data_origin") != "REAL":
        raise RealBenchmarkError(f"{path}: inventory must declare data_origin REAL")
    return inventory


def _data_root(inventory: dict[str, Any], override: str | None) -> Path:
    raw = override or os.environ.get("XYNAPSE_DATA_ROOT") or inventory.get("data_root")
    if not isinstance(raw, str) or not raw.strip():
        raise RealBenchmarkError("data root is missing; pass --data-root or set XYNAPSE_DATA_ROOT")
    root = Path(raw).expanduser().resolve()
    if not root.is_dir():
        raise RealBenchmarkError(f"{root}: real-data root does not exist or is not a directory")
    return root


def _resolve_inventory_path(raw_path: str, inventory: dict[str, Any], data_root: Path) -> Path:
    source_root = Path(str(inventory.get("data_root", ""))).expanduser().resolve()
    source = Path(raw_path).expanduser()
    if source.is_absolute():
        try:
            relative = source.relative_to(source_root)
        except ValueError as exc:
            raise RealBenchmarkError(
                f"inventory path {source} is outside its recorded data_root {source_root}"
            ) from exc
        return data_root / relative
    return data_root / source


def _verified_file(path: Path, expected_sha256: str, role: str) -> str:
    observed = _sha256_file(path)
    if observed != expected_sha256:
        raise RealBenchmarkError(
            f"{path}: {role} SHA-256 mismatch; expected {expected_sha256}, observed {observed}"
        )
    return observed


def _verified_processed_entry(
    name: str, inventory: dict[str, Any], data_root: Path
) -> tuple[Path, dict[str, Any]]:
    entry = inventory.get("processed_files", {}).get(name)
    if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
        raise RealBenchmarkError(f"inventory is missing processed_files.{name}.path")
    if not isinstance(entry.get("sha256"), str):
        raise RealBenchmarkError(f"inventory is missing processed_files.{name}.sha256")
    path = _resolve_inventory_path(entry["path"], inventory, data_root)
    _verified_file(path, entry["sha256"], name)
    return path, entry


def _find_case_study_assay(
    inventory: dict[str, Any], protein_id: str, target: str, assay_id: str
) -> dict[str, Any] | None:
    assays = inventory.get("protein_gym_case_study_assays", [])
    if not isinstance(assays, list):
        raise RealBenchmarkError("inventory field protein_gym_case_study_assays must be a list")
    matches = [row for row in assays if isinstance(row, dict) and (
        row.get("protein_id"), row.get("target"), row.get("assay_id")
    ) == (protein_id, target, assay_id)]
    if len(matches) > 1:
        raise RealBenchmarkError(f"inventory has duplicate case-study assay entry {assay_id!r}")
    return matches[0] if matches else None


def _load_case_study_labels(
    assay: dict[str, Any], inventory: dict[str, Any], data_root: Path
) -> tuple[dict[tuple[str, int, str, str], float], dict[str, str]]:
    member = assay.get("member")
    assay_sha = assay.get("sha256")
    archive_sha = assay.get("source_archive_sha256")
    source_url = assay.get("source_url")
    mutant_column = assay.get("mutant_column_in_archive")
    if not all(isinstance(value, str) and value for value in (member, assay_sha, archive_sha, source_url, mutant_column)):
        raise RealBenchmarkError(
            f"inventory assay {assay.get('assay_id')!r} lacks member, checksums, source URL, or mutant column"
        )

    archive_file = next((
        (raw_path, entry) for raw_path, entry in inventory.get("source_files", {}).items()
        if Path(raw_path).name == "DMS_ProteinGym_substitutions.zip"
    ), None)
    if archive_file is None:
        raise RealBenchmarkError("inventory is missing the verified ProteinGym archive source_files entry")
    archive_raw_path, archive_entry = archive_file
    archive_path = _resolve_inventory_path(archive_raw_path, inventory, data_root)
    if archive_entry.get("sha256") != archive_sha:
        raise RealBenchmarkError(
            f"{archive_path}: assay archive checksum differs from source_files inventory entry"
        )
    _verified_file(archive_path, archive_sha, "ProteinGym archive")
    try:
        with zipfile.ZipFile(archive_path) as archive:
            member_bytes = archive.read(member)
    except (OSError, KeyError, zipfile.BadZipFile) as exc:
        raise RealBenchmarkError(f"{archive_path}: cannot read recorded archive member {member!r}: {exc}") from exc
    if _sha256_bytes(member_bytes) != assay_sha:
        raise RealBenchmarkError(
            f"{archive_path}:{member}: assay member checksum mismatch; expected {assay_sha}, "
            f"observed {_sha256_bytes(member_bytes)}"
        )
    try:
        frame = pd.read_csv(io.BytesIO(member_bytes))
    except Exception as exc:
        raise RealBenchmarkError(f"{archive_path}:{member}: cannot parse recorded assay CSV: {exc}") from exc
    required = (mutant_column, "DMS_score")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise RealBenchmarkError(f"{archive_path}:{member}: assay CSV missing required columns {missing}")
    labels: dict[tuple[str, int, str, str], float] = {}
    protein_id = str(assay["protein_id"])
    for row_number, row in enumerate(frame.loc[:, list(required)].itertuples(index=False, name=None), start=2):
        token, raw_value = row
        try:
            parsed = parse_mutation(str(token), protein_id=protein_id)
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise RealBenchmarkError(
                f"{archive_path}:{member}: row {row_number} has invalid mutation/value "
                f"({token!r}, {raw_value!r}): {exc}"
            ) from exc
        if not np.isfinite(value):
            raise RealBenchmarkError(
                f"{archive_path}:{member}: row {row_number} DMS_score must be finite, got {raw_value!r}"
            )
        key = parsed.stable_key
        if key in labels:
            raise RealBenchmarkError(f"{archive_path}:{member}: duplicate mutation key at CSV row {row_number}: {key}")
        labels[key] = value
    return labels, {
        f"ProteinGym:{assay['assay_id']}:csv_member": assay_sha,
        "ProteinGym:DMS_ProteinGym_substitutions.zip": archive_sha,

    }


def _load_processed_labels(
    protein_id: str, target: str, assay_id: str, inventory: dict[str, Any], data_root: Path
) -> tuple[dict[tuple[str, int, str, str], float], dict[str, str]]:
    table_name = "labels_function.parquet" if target == "function" else "labels_ddg.parquet"
    path, entry = _verified_processed_entry(table_name, inventory, data_root)
    try:
        frame = pd.read_parquet(path)
    except Exception as exc:
        raise RealBenchmarkError(f"{path}: cannot read verified label parquet: {exc}") from exc
    required = {"protein_id", "position", "wt", "mut", "assay_id" if "assay_id" in frame.columns else "source"}
    value_column = "score_norm" if target == "function" else "ddg"
    required.add(value_column)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RealBenchmarkError(f"{path}: label table missing required columns {missing}")
    assay_column = "assay_id" if "assay_id" in frame.columns else "source"
    protein_rows = frame.loc[frame["protein_id"].astype("string").eq(protein_id)]
    if assay_column == "assay_id":
        selected = protein_rows.loc[protein_rows[assay_column].astype("string").eq(assay_id)]
    elif assay_id == protein_id:
        source_values = sorted(protein_rows[assay_column].dropna().astype(str).unique().tolist())
        if len(source_values) != 1:
            raise RealBenchmarkError(
                f"{path}: expected one recorded source for {protein_id!r}, found {source_values}"
            )
        selected = protein_rows
    else:
        selected = protein_rows.loc[protein_rows[assay_column].astype("string").eq(assay_id)]
    if selected.empty:
        raise RealBenchmarkError(
            f"{path}: no real {target} labels for protein_id={protein_id!r}, {assay_column}={assay_id!r}"
        )
    labels: dict[tuple[str, int, str, str], float] = {}
    for row_number, row in enumerate(selected.loc[:, ["protein_id", "position", "wt", "mut", value_column]].itertuples(index=False, name=None), start=1):
        protein, position, wt, mutant, raw_value = row
        if isinstance(position, (bool, np.bool_)) or not isinstance(position, (int, np.integer)):
            raise RealBenchmarkError(
                f"{path}: filtered row {row_number}, column 'position' must be an integer, got {position!r}"
            )
        try:
            key = MutationKey(str(protein), int(position), str(wt), str(mutant)).stable_key
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise RealBenchmarkError(f"{path}: filtered row {row_number} has invalid mutation/value: {exc}") from exc
        if not np.isfinite(value):
            raise RealBenchmarkError(f"{path}: filtered row {row_number}, column {value_column!r} is not finite")
        if key in labels:
            raise RealBenchmarkError(f"{path}: duplicate label key {key}; choose a single replicate policy first")
        labels[key] = value
    return labels, {f"processed:{table_name}": str(entry["sha256"])}


def _prereg_assignments(text: str, source: str) -> list[dict[str, Any]]:
    begin = "<!-- LOOP:PREREG:BEGIN -->"
    end = "<!-- LOOP:PREREG:END -->"
    if text.count(begin) != 1 or text.count(end) != 1 or text.index(begin) > text.index(end):
        raise RealBenchmarkError(f"{source}: expected exactly one ordered machine-readable preregistration block")
    raw_json = text.split(begin, 1)[1].split(end, 1)[0].strip()
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise RealBenchmarkError(f"{source}: preregistration block is not valid JSON: {exc}") from exc
    assignments = payload.get("assignments") if isinstance(payload, dict) else None
    if not isinstance(assignments, list) or not assignments or any(not isinstance(row, dict) for row in assignments):
        raise RealBenchmarkError(f"{source}: preregistration assignments must be a non-empty list of objects")
    return assignments


def _git_show(commit: str, path: str) -> str:
    try:
        return subprocess.run(
            ["git", "show", f"{commit}:{path}"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RealBenchmarkError(f"{commit}: cannot read committed {path}: {exc}") from exc


def _resolve_commit_sha(commit: str) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--verify", f"{commit}^{{commit}}"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RealBenchmarkError(f"{commit!r} is not a valid commit SHA") from exc


def _verify_preregistration(
    commit: str,
    *,
    protein_id: str,
    target: str,
    assay_id: str,
    split: str,
    objective: str,
) -> None:
    if not commit or len(commit) < 7:
        raise RealBenchmarkError("--prereg-commit must name the committed pre-registration before evaluation")
    try:
        resolved_commit = subprocess.run(
            ["git", "rev-parse", "--verify", f"{commit}^{{commit}}"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RealBenchmarkError(f"{commit!r} is not a valid pre-registration commit") from exc
    committed_assignments = _prereg_assignments(
        _git_show(resolved_commit, "docs/loop/PREREG.md"), f"{resolved_commit}:docs/loop/PREREG.md"
    )
    current_text = _git_show("HEAD", "docs/loop/PREREG.md")
    current_assignments = _prereg_assignments(current_text, "HEAD:docs/loop/PREREG.md")
    match = [row for row in committed_assignments if (
        row.get("protein_id"), row.get("target"), row.get("assay_id"), row.get("split"), row.get("objective")
    ) == (protein_id, target, assay_id, split, objective)]
    if len(match) != 1:
        raise RealBenchmarkError(
            f"committed preregistration has no unique assignment for {protein_id}/{target}/{assay_id}/{split}/{objective}"
        )
    recorded_sha = f"Pre-registration commit: `{resolved_commit}`"
    if recorded_sha not in current_text:
        raise RealBenchmarkError(
            f"HEAD:docs/loop/PREREG.md must record {recorded_sha} before evaluation"
        )
    if committed_assignments != current_assignments:
        raise RealBenchmarkError("HEAD preregistration assignments differ from the preregistered commit")


def load_real_assay(
    *,
    inventory_path: Path,
    protein_id: str,
    target: str,
    assay_id: str,
    data_root_override: str | None = None,
    pool_path: Path | None = None,
    provenance_path: Path | None = None,
) -> RealAssay:
    inventory = _read_inventory(inventory_path)
    data_root = _data_root(inventory, data_root_override)
    prediction_entry = inventory.get("processed_files", {}).get("predictions.parquet", {})
    generated = [
        row for row in inventory.get("pipeline_generated_pools", [])
        if isinstance(row, dict)
        and row.get("protein_id") == protein_id
        and row.get("target") == target
    ]
    if len(generated) > 1:
        raise RealBenchmarkError(f"inventory contains multiple generated pools for {protein_id}/{target}")
    if pool_path is None and generated:
        raw_pool_path = generated[0].get("output_path")
        if not isinstance(raw_pool_path, str):
            raise RealBenchmarkError(f"generated pool inventory for {protein_id} lacks output_path")
        pool_path = _resolve_inventory_path(raw_pool_path, inventory, data_root)
    elif pool_path is None:
        if not isinstance(prediction_entry, dict) or not isinstance(prediction_entry.get("path"), str):
            raise RealBenchmarkError("inventory is missing processed_files.predictions.parquet.path")
        pool_path = _resolve_inventory_path(prediction_entry["path"], inventory, data_root)
    if provenance_path is not None:
        provenance = provenance_path
    else:
        pool_directory = pool_path if pool_path.is_dir() else pool_path.parent
        sidecar = pool_directory / "pipeline_summary.json"
        provenance = sidecar if sidecar.is_file() else inventory_path
    try:
        pool = load_candidates(pool_path, protein_id, target, provenance_path=provenance)
    except CandidateLoadError as exc:
        raise RealBenchmarkError(f"candidate pool is not provenance-verified: {exc}") from exc
    case_study = _find_case_study_assay(inventory, protein_id, target, assay_id)
    if case_study is not None:
        labels, label_checksums = _load_case_study_labels(case_study, inventory, data_root)
    else:
        labels, label_checksums = _load_processed_labels(
            protein_id, target, assay_id, inventory, data_root
        )
    transformer = FeatureTransformer(target)
    design = transformer.fit_transform(pool)
    anchor_name = "ddg_pred" if target == "stability" else "logit_p_impact"
    anchor_index = design.feature_names.index(anchor_name)
    pool_source = Path(pool_path)
    if pool_source.is_dir() or pool_source.suffix.lower() != ".parquet":
        predictions_path = pool_source / "predictions.parquet"
        features_path = pool_source / "features_tier1.parquet"
    else:
        predictions_path = pool_source if pool_source.name == "predictions.parquet" else pool_source.parent / "predictions.parquet"
        features_path = pool_source if pool_source.name == "features_tier1.parquet" else pool_source.parent / "features_tier1.parquet"
    dataset_checksums = {
        "predictions.parquet": _sha256_file(predictions_path),
        "features_tier1.parquet": _sha256_file(features_path),
        "model_artifact_manifest.json": _sha256_file(ROOT / "reports/model_artifact_bundle.json"),
        **label_checksums,
    }

    return RealAssay(
        assay_id=assay_id,
        target=target,
        candidate_pool=pool,
        feature_matrix=design.matrix,
        feature_names=design.feature_names,
        anchor_values=design.matrix[:, anchor_index],
        labels=labels,
        data_origin="REAL",
        dataset_ids=(assay_id,),
        dataset_checksums=dataset_checksums,
    )


def _source_tree_hash() -> str:
    digest = sha256()
    for path in sorted((ROOT / "src" / "xynapse" / "loop").glob("*.py")):
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _git_metadata() -> tuple[str, bool]:
    try:
        git_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", "src/xynapse/loop", "configs/loop.yaml",
             "scripts/run_loop_benchmark.py"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RealBenchmarkError(f"could not record benchmark git provenance: {exc}") from exc
    return git_sha, bool(status)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def _load_committed_frozen_params(
    path: Path, *, target: str, prereg_commit: str, config_hash: str, config: dict[str, Any]
) -> tuple[dict[str, float | int], float, str]:
    resolved = path.resolve()
    expected_path = ROOT / "reports/loop/frozen_loop_params.json"
    if resolved != expected_path.resolve():
        raise RealBenchmarkError(f"test evaluation requires the canonical frozen params file {expected_path}")
    try:
        current_bytes = resolved.read_bytes()
    except OSError as exc:
        raise RealBenchmarkError(f"{resolved}: frozen development parameters are unavailable: {exc}") from exc
    current_hash = _sha256_bytes(current_bytes)
    try:
        committed_text = _git_show("HEAD", "reports/loop/frozen_loop_params.json")
    except RealBenchmarkError as exc:
        raise RealBenchmarkError("test evaluation is blocked until frozen_loop_params.json is committed") from exc
    if _sha256_bytes(committed_text.encode("utf-8")) != current_hash:
        raise RealBenchmarkError("frozen_loop_params.json differs from the committed dev freeze; commit it before test")
    try:
        payload = json.loads(current_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RealBenchmarkError(f"{resolved}: invalid frozen parameter JSON: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("data_origin") != "REAL":
        raise RealBenchmarkError(f"{resolved}: frozen parameters must be a REAL artifact")
    if payload.get("split") != "dev":
        raise RealBenchmarkError(f"{resolved}: frozen parameters must declare split='dev'")
    dataset_ids = payload.get("dataset_ids")
    dataset_checksums = payload.get("dataset_checksums")
    if not isinstance(dataset_ids, list) or not dataset_ids or not isinstance(dataset_checksums, dict) or not dataset_checksums:
        raise RealBenchmarkError(f"{resolved}: dev dataset_ids and dataset_checksums are required")
    configured_dev_ids = {
        row["assay_id"] for row in config["proteins"]["benchmark"] if row["split"] == "dev"
    }
    if not set(dataset_ids) <= configured_dev_ids:
        raise RealBenchmarkError(f"{resolved}: frozen dataset_ids include a non-dev or unregistered assay")
    if payload.get("config_hash") != config_hash:
        raise RealBenchmarkError(f"{resolved}: config_hash does not match the current configs/loop.yaml")
    if payload.get("prereg_commit") != prereg_commit:
        raise RealBenchmarkError(f"{resolved}: prereg_commit differs from the requested preregistration")
    selection = payload.get("selection")
    selected = selection.get(target) if isinstance(selection, dict) else None
    if not isinstance(selected, dict):
        raise RealBenchmarkError(f"{resolved}: selection.{target} is missing or malformed")
    parameters = selected.get("parameters")
    if not isinstance(parameters, dict) or set(parameters) != {"ucb_beta", "explore_frac", "max_per_position"}:
        raise RealBenchmarkError(f"{resolved}: selection.{target}.parameters is missing or malformed")
    beta = parameters["ucb_beta"]
    explore = parameters["explore_frac"]
    cap = parameters["max_per_position"]
    grid = config["dev_grid"]
    if beta not in grid["ucb_beta"] or explore not in grid["explore_frac"] or cap not in grid["max_per_position"]:
        raise RealBenchmarkError(f"{resolved}: selection.{target}.parameters are outside the registered dev_grid")
    variance_inflation = selected.get("variance_inflation")
    if isinstance(variance_inflation, bool) or not isinstance(variance_inflation, (int, float)):
        raise RealBenchmarkError(f"{resolved}: selection.{target}.variance_inflation is missing or malformed")
    if not np.isfinite(float(variance_inflation)) or float(variance_inflation) <= 0.0:
        raise RealBenchmarkError(f"{resolved}: selection.{target}.variance_inflation must be finite and positive")
    return {"ucb_beta": beta, "explore_frac": explore, "max_per_position": cap}, float(variance_inflation), current_hash


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    inventory_path = args.inventory.resolve()
    inventory = _read_inventory(inventory_path)
    if _find_case_study_assay(inventory, args.protein, args.target, args.assay_id) is not None:
        raise RealBenchmarkError("PTEN/TP53 case-study assays are demo-only and cannot enter dev/test benchmarks")
    heldout = inventory.get("heldout_feature_label_intersections", [])
    if not any(
        isinstance(row, dict) and row.get("protein_id") == args.protein and row.get("target") == args.target
        for row in heldout
    ):
        raise RealBenchmarkError(
            f"{args.protein}/{args.target} is not a recorded held-out assay in DATA_INVENTORY.json"
        )
    prereg_commit = _resolve_commit_sha(args.prereg_commit)
    _verify_preregistration(
        prereg_commit,
        protein_id=args.protein,
        target=args.target,
        assay_id=args.assay_id,
        split=args.split,
        objective=args.objective,
    )
    config = load_config()
    config_path = ROOT / "configs" / "loop.yaml"
    config_hash = _sha256_file(config_path)
    frozen_params_hash: str | None = None
    variance_inflation = 1.0
    if args.split == "test":
        params_path = Path(getattr(args, "frozen_params", ROOT / "reports/loop/frozen_loop_params.json"))
        frozen_params, variance_inflation, frozen_params_hash = _load_committed_frozen_params(
            params_path,
            target=args.target,
            prereg_commit=prereg_commit,
            config_hash=config_hash,
            config=config,
        )
        config.update(frozen_params)
    assay = load_real_assay(
        inventory_path=inventory_path,
        protein_id=args.protein,
        target=args.target,
        assay_id=args.assay_id,
        data_root_override=args.data_root,
        pool_path=args.pool,
        provenance_path=args.provenance,
    )
    mode = "quick" if args.quick else "full"
    seed_count = int(config["n_seeds_quick"] if args.quick else config["n_seeds_full"])
    git_sha, working_tree_dirty = _git_metadata()
    source_hash = _source_tree_hash()
    strategies = sorted(STRATEGY_REGISTRY)
    episodes: list[dict[str, Any]] = []
    episode_directory = args.out / "episodes"
    for condition in ("as_is", "sign_flipped"):
        for strategy in strategies:
            for seed_offset in range(seed_count):
                seed = int(config["seed_base"] + seed_offset)
                episode = simulate_episode(
                    assay,
                    strategy,
                    config,
                    seed=seed,
                    condition=condition,
                    objective=args.objective,
                    variance_inflation=variance_inflation,
                )
                episode.update({
                    "split": args.split,
                    "prereg_commit": prereg_commit,
                    "config_hash": config_hash,
                    "frozen_loop_params_sha256": frozen_params_hash,
                    "git_sha": git_sha,
                    "working_tree_dirty": working_tree_dirty,
                    "source_tree_sha256": source_hash,
                })
                filename = f"{assay.assay_id}__{args.split}__{condition}__{strategy}__seed-{seed}.json"
                _write_json(episode_directory / filename, episode)
                episodes.append(episode)
    aggregate = aggregate_episode_metrics(
        episodes,
        bootstrap_B=int(config["bootstrap_B"]),
        seed=int(config["seed_base"]),
    )
    label_values = np.asarray(list(assay.labels.values()), dtype=np.float64)
    scored_keys = set(
        assay.candidate_pool.loc[:, ["protein_id", "position", "wt", "mut"]]
        .itertuples(index=False, name=None)
    )
    intersection_count = len(scored_keys & set(assay.labels))
    payload: dict[str, Any] = {
        "data_origin": "REAL",
        "dataset_ids": list(assay.dataset_ids),
        "dataset_checksums": assay.dataset_checksums,
        "assay_data_summary": {
            "n_scored": len(scored_keys),
            "n_labels": len(assay.labels),
            "n_intersection": intersection_count,
            "coverage_fraction_of_labels": float(intersection_count / len(assay.labels)),
            "coverage_fraction_of_scored_pool": float(intersection_count / len(scored_keys)),
            "label_distribution": {
                "n": int(label_values.size),
                "min": float(np.min(label_values)),
                "median": float(np.median(label_values)),
                "max": float(np.max(label_values)),
            },
        },
        "protein_id": args.protein,
        "target": args.target,
        "assay_id": assay.assay_id,
        "split": args.split,
        "prereg_commit": prereg_commit,
        "mode": mode,
        "config_hash": config_hash,
        "frozen_loop_params_sha256": frozen_params_hash,
        "variance_inflation": variance_inflation,
        "git_sha": git_sha,
        "working_tree_dirty": working_tree_dirty,
        "source_tree_sha256": source_hash,
        "seed_base": int(config["seed_base"]),
        "n_seeds": seed_count,
        "strategy_names": strategies,
        "primary_metric": "EF@B",
        "aggregate": aggregate,
        "episode_count": len(episodes),
    }
    _write_json(args.out / f"{args.protein}__{assay.assay_id}__aggregated.json", payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=ROOT / "docs/loop/DATA_INVENTORY.json")
    parser.add_argument("--data-root", help="real-data root; defaults to XYNAPSE_DATA_ROOT or the verified inventory")
    parser.add_argument("--pool", type=Path, help="verified prediction parquet or directory containing both candidate tables")
    parser.add_argument("--provenance", type=Path, help="pipeline_summary.json or equivalent verified inventory record")
    parser.add_argument("--protein", required=True)
    parser.add_argument("--target", required=True, choices=("stability", "function"))
    parser.add_argument("--assay-id", required=True)
    parser.add_argument("--split", required=True, choices=("dev", "test"), help="must match the committed preregistration")
    parser.add_argument("--prereg-commit", required=True, help="commit containing docs/loop/PREREG.md")
    parser.add_argument(
        "--frozen-params", type=Path, default=ROOT / "reports/loop/frozen_loop_params.json",
        help="committed dev-only parameter freeze required for test split evaluation",
    )
    parser.add_argument("--objective", required=True, choices=("maximize", "minimize"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="run the configured quick seed count")
    mode.add_argument("--full", action="store_true", help="run the configured full seed count")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/loop")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        payload = run_benchmark(args)
    except (RealBenchmarkError, SimulationError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "data_origin": payload["data_origin"],
        "dataset_ids": payload["dataset_ids"],
        "assay_id": payload["assay_id"],
        "split": payload["split"],
        "aggregated_json": str(args.out / f"{args.protein}__{payload['assay_id']}__aggregated.json"),
        "episode_count": payload["episode_count"],
        "config_hash": payload["config_hash"],
        "git_sha": payload["git_sha"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
