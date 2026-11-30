"""Integrity-checked, resumable real-pool Lab Loop sessions."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .acquire import propose_batch
from .columns import ANCHOR_COLUMN_BY_TARGET, MUTATION_KEY_COLUMNS
from .config import load_config
from .direction import DirectionResult, infer_direction
from .features import FeatureTransformer
from .io import CandidateLoadError, load_candidates, load_observations
from .model import GroupedBayesianLinear
from .schema import MutationKey


STATE_SCHEMA_VERSION = 1


class LoopStateError(ValueError):
    """A resumable state file or session operation is invalid."""

    def __init__(self, message: str, *, error_report: pd.DataFrame | None = None) -> None:
        super().__init__(message)
        self.error_report = error_report


def _canonical_json(value: Any) -> bytes:
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise LoopStateError(f"state contains a value that cannot be represented as strict JSON: {exc}") from exc


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise LoopStateError(f"{path}: could not read file for fingerprint: {exc}") from exc
    return digest.hexdigest()


def _config_path() -> Path:
    return Path(__file__).resolve().parents[3] / "configs" / "loop.yaml"


def _config_hash() -> str:
    return _sha256_file(_config_path())


def _candidate_table_paths(source: Path) -> tuple[Path, Path]:
    if source.is_dir() or source.suffix.lower() != ".parquet":
        return source / "predictions.parquet", source / "features_tier1.parquet"
    if source.name == "features_tier1.parquet":
        return source.parent / "predictions.parquet", source
    return source, source.parent / "features_tier1.parquet"


def _resolve_session_inputs(pool_path: str, provenance_path: str | None) -> tuple[Path, Path | None]:
    recorded_pool = Path(pool_path).expanduser()
    if recorded_pool.exists():
        resolved_pool = recorded_pool.resolve()
    else:
        project_root = Path(__file__).resolve().parents[3]
        inventory_path = project_root / "docs/loop/DATA_INVENTORY.json"
        data_root_text = os.environ.get("XYNAPSE_DATA_ROOT")
        if not data_root_text and inventory_path.is_file():
            try:
                inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
                data_root_text = inventory.get("data_root") if isinstance(inventory, dict) else None
            except (OSError, json.JSONDecodeError):
                data_root_text = None
        if not data_root_text:
            raise LoopStateError(
                f"{recorded_pool}: saved pool path is unavailable; set XYNAPSE_DATA_ROOT to the real data root"
            )
        data_root = Path(data_root_text).expanduser()
        if not data_root.is_dir():
            raise LoopStateError(f"{data_root}: XYNAPSE_DATA_ROOT does not exist")
        parts = recorded_pool.parts
        processed_index = max((index for index, part in enumerate(parts) if part == "processed"), default=-1)
        tail = Path(*parts[processed_index + 1:]) if processed_index >= 0 and processed_index + 1 < len(parts) else Path()
        candidates = [data_root / "processed" / tail, data_root / "processed"]
        resolved_pool = next((candidate.resolve() for candidate in candidates if candidate.exists()), None)
        if resolved_pool is None:
            raise LoopStateError(
                f"{recorded_pool}: could not rebase saved pool beneath {data_root}/processed; "
                "set XYNAPSE_DATA_ROOT to the matching real-data inventory root"
            )
    project_root = Path(__file__).resolve().parents[3]
    recorded_provenance = Path(provenance_path).expanduser() if provenance_path else None
    if recorded_provenance is not None and recorded_provenance.is_file():
        resolved_provenance = recorded_provenance.resolve()
    else:
        adjacent_summary = (
            resolved_pool / "pipeline_summary.json"
            if resolved_pool.is_dir()
            else resolved_pool.parent / "pipeline_summary.json"
        )
        inventory_path = project_root / "docs/loop/DATA_INVENTORY.json"
        if adjacent_summary.is_file():
            resolved_provenance = adjacent_summary
        else:
            resolved_provenance = inventory_path if inventory_path.is_file() else None
    return resolved_pool, resolved_provenance


def _pool_dataset_checksums(source: Path, protein_id: str, target: str) -> tuple[list[str], dict[str, str]]:
    prediction_path, feature_path = _candidate_table_paths(source)
    manifest_path = Path(__file__).resolve().parents[3] / "reports" / "model_artifact_bundle.json"
    checksums = {
        f"{protein_id}:{target}:predictions.parquet": _sha256_file(prediction_path),
        f"{protein_id}:{target}:features_tier1.parquet": _sha256_file(feature_path),
        f"{protein_id}:model_artifact_bundle.json": _sha256_file(manifest_path),
    }
    return [f"{protein_id}:{target}"], checksums


def _pool_fingerprint(pool: pd.DataFrame, target: str) -> str:
    anchor = ANCHOR_COLUMN_BY_TARGET[target]
    if anchor not in pool.columns:
        raise LoopStateError(f"candidate pool lacks target anchor column {anchor!r}")
    records: list[list[Any]] = []
    rows = pool.loc[:, list(MUTATION_KEY_COLUMNS) + [anchor]].itertuples(index=False, name=None)
    for protein, position, wt, mutant, value in rows:
        number = float(value)
        if not math.isfinite(number):
            raise LoopStateError(f"candidate anchor {anchor!r} is non-finite for {(protein, position, wt, mutant)}")
        records.append([str(protein), int(position), str(wt), str(mutant), number.hex()])
    records.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return _sha256_bytes(_canonical_json({"target": target, "keys_and_anchor_hex": records}))


def _normalize_observations(records: Any, protein_id: str) -> list[dict[str, Any]]:
    if not isinstance(records, list):
        raise LoopStateError("state field 'observations' must be a list")
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[str, int, str, str]] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise LoopStateError(f"state observations[{index}] must be an object")
        try:
            key = MutationKey(
                record.get("protein_id"), record.get("position"), record.get("wt"), record.get("mut")
            )
            value = float(record.get("value"))
            replicate_count = record.get("replicate_count", 1)
        except (TypeError, ValueError, OverflowError) as exc:
            raise LoopStateError(f"state observations[{index}] has an invalid mutation or value: {exc}") from exc
        if key.protein_id != protein_id:
            raise LoopStateError(f"state observations[{index}] belongs to {key.protein_id!r}, expected {protein_id!r}")
        if not math.isfinite(value):
            raise LoopStateError(f"state observations[{index}].value must be finite")
        if type(replicate_count) is not int or replicate_count < 1:
            raise LoopStateError(f"state observations[{index}].replicate_count must be a positive integer")
        if key.stable_key in seen:
            raise LoopStateError(f"state contains duplicate observation key {key.stable_key}")
        seen.add(key.stable_key)
        normalized.append({
            "protein_id": key.protein_id,
            "position": key.position,
            "wt": key.wt,
            "mut": key.mut,
            "value": value,
            "replicate_count": replicate_count,
        })
    normalized.sort(key=lambda row: (row["protein_id"], row["position"], row["wt"], row["mut"]))
    return normalized


def _state_checksum(payload: dict[str, Any]) -> str:
    unsigned = {key: value for key, value in payload.items() if key != "self_checksum"}
    return _sha256_bytes(_canonical_json(unsigned))


def _write_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary_name = stream.name
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except OSError as exc:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink(missing_ok=True)
            except OSError:
                pass
        raise LoopStateError(f"{path}: could not atomically write state/output: {exc}") from exc


def _save_state(path: str | Path, payload: dict[str, Any]) -> None:
    state_path = Path(path).expanduser().resolve()
    to_write = dict(payload)
    to_write["self_checksum"] = _state_checksum(to_write)
    _write_atomic(state_path, _canonical_json(to_write) + b"\n")


def _read_json(path: str | Path) -> dict[str, Any]:
    state_path = Path(path).expanduser()
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LoopStateError(f"{state_path}: could not read valid state JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise LoopStateError(f"{state_path}: state JSON must be an object")
    observed = payload.get("self_checksum")
    if not isinstance(observed, str) or observed != _state_checksum(payload):
        raise LoopStateError(f"{state_path}: self-checksum mismatch; state is incomplete or was modified")
    if payload.get("schema_version") != STATE_SCHEMA_VERSION:
        raise LoopStateError(
            f"{state_path}: unsupported schema_version {payload.get('schema_version')!r}; expected {STATE_SCHEMA_VERSION}"
        )
    expected_config_hash = _config_hash()
    if payload.get("config_sha256") != expected_config_hash:
        raise LoopStateError(
            f"{state_path}: config hash mismatch; state={payload.get('config_sha256')!r}, "
            f"current={expected_config_hash}"
        )
    required = {
        "pool_path", "provenance_path", "protein_id", "target", "objective", "pool_fingerprint",
        "observations", "round_counter", "round_seeds", "schema_version", "config_sha256",
        "last_batch", "self_checksum",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise LoopStateError(f"{state_path}: missing required state fields {missing}")
    if payload["target"] not in ANCHOR_COLUMN_BY_TARGET:
        raise LoopStateError(f"{state_path}: invalid target {payload['target']!r}")
    if payload["objective"] not in {"maximize", "minimize"}:
        raise LoopStateError(f"{state_path}: invalid objective {payload['objective']!r}")
    if type(payload["round_counter"]) is not int or payload["round_counter"] < 0:
        raise LoopStateError(f"{state_path}: round_counter must be a non-negative integer")
    if not isinstance(payload["round_seeds"], list) or len(payload["round_seeds"]) != payload["round_counter"]:
        raise LoopStateError(f"{state_path}: round_seeds must contain exactly one seed per completed proposal round")
    if any(type(seed) is not int or seed < 0 for seed in payload["round_seeds"]):
        raise LoopStateError(f"{state_path}: round_seeds must contain non-negative integers")
    payload["observations"] = _normalize_observations(payload["observations"], str(payload["protein_id"]))
    payload.setdefault("dataset_ids", [])
    payload.setdefault("dataset_checksums", {})
    payload.setdefault("result_sources", [])
    if not isinstance(payload["dataset_ids"], list) or not all(isinstance(value, str) for value in payload["dataset_ids"]):
        raise LoopStateError(f"{state_path}: dataset_ids must be a list of strings")
    if not isinstance(payload["dataset_checksums"], dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in payload["dataset_checksums"].items()
    ):
        raise LoopStateError(f"{state_path}: dataset_checksums must map strings to SHA-256 strings")
    if not isinstance(payload["result_sources"], list):
        raise LoopStateError(f"{state_path}: result_sources must be a list")
    eligible = payload.get("eligible_keys")
    if eligible is not None and not isinstance(eligible, list):
        raise LoopStateError(f"{state_path}: eligible_keys must be a list or null")
    return payload


def _load_session(path: str | Path) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any], FeatureTransformer, Any]:
    payload = _read_json(path)
    original_pool_path = payload["pool_path"]
    original_provenance_path = payload["provenance_path"]
    resolved_pool, provenance_path = _resolve_session_inputs(original_pool_path, original_provenance_path)
    payload["pool_path"] = str(resolved_pool)
    payload["provenance_path"] = str(provenance_path) if provenance_path is not None else None
    try:
        pool = load_candidates(
            resolved_pool, payload["protein_id"], payload["target"],
            provenance_path=provenance_path,
        )
    except CandidateLoadError as exc:
        raise LoopStateError(f"state pool provenance/load failed: {exc}") from exc
    eligible_keys = payload.get("eligible_keys")
    if eligible_keys is not None:
        normalized_keys: set[tuple[str, int, str, str]] = set()
        for index, raw_key in enumerate(eligible_keys):
            if not isinstance(raw_key, list) or len(raw_key) != 4:
                raise LoopStateError(f"state eligible_keys[{index}] must contain protein_id, position, wt, mut")
            try:
                key = MutationKey(raw_key[0], raw_key[1], raw_key[2], raw_key[3]).stable_key
            except (TypeError, ValueError) as exc:
                raise LoopStateError(f"state eligible_keys[{index}] is invalid: {exc}") from exc
            normalized_keys.add(key)
        pool_keys = set(pool.loc[:, list(MUTATION_KEY_COLUMNS)].itertuples(index=False, name=None))
        missing_keys = sorted(normalized_keys - pool_keys)
        if missing_keys:
            raise LoopStateError(f"state eligibility filter contains keys outside the verified pool: {missing_keys[:3]}")
        if not normalized_keys:
            raise LoopStateError("state eligibility filter contains no candidate keys")
        pool = pool.loc[
            pool.loc[:, list(MUTATION_KEY_COLUMNS)].apply(tuple, axis=1).isin(normalized_keys)
        ].copy().sort_values(list(MUTATION_KEY_COLUMNS), kind="mergesort").reset_index(drop=True)
    observed_fingerprint = _pool_fingerprint(pool, payload["target"])
    if observed_fingerprint != payload["pool_fingerprint"]:
        raise LoopStateError(
            f"{path}: candidate pool fingerprint mismatch; state={payload['pool_fingerprint']}, "
            f"loaded={observed_fingerprint}"
        )
    verified_dataset_ids, verified_checksums = _pool_dataset_checksums(
        resolved_pool, payload["protein_id"], payload["target"]
    )
    mismatched_checksums = {
        key: {"state": payload["dataset_checksums"].get(key), "observed": value}
        for key, value in verified_checksums.items()
        if key in payload["dataset_checksums"] and payload["dataset_checksums"][key] != value
    }
    if mismatched_checksums:
        raise LoopStateError(f"{path}: saved pool dataset checksums differ from verified files: {mismatched_checksums}")

    payload["dataset_ids"] = sorted(set(payload["dataset_ids"] + verified_dataset_ids))
    payload["dataset_checksums"].update(verified_checksums)
    config = load_config()
    transformer = FeatureTransformer(payload["target"])
    design = transformer.fit_transform(pool)
    model = _fit_model(payload, pool, design, config)
    return payload, pool, config, transformer, (design, model)


def _fit_model(payload: dict[str, Any], pool: pd.DataFrame, design: Any, config: dict[str, Any]) -> GroupedBayesianLinear | None:
    observations = payload["observations"]
    if not observations:
        return None
    row_index = {
        (str(row.protein_id), int(row.position), str(row.wt), str(row.mut)): index
        for index, row in enumerate(pool.loc[:, list(MUTATION_KEY_COLUMNS)].itertuples(index=False))
    }
    try:
        indices = [row_index[(item["protein_id"], item["position"], item["wt"], item["mut"])] for item in observations]
    except KeyError as exc:
        raise LoopStateError(f"saved observation is no longer present in the verified candidate pool: {exc}") from exc
    prior = config["default_prior"]
    model = GroupedBayesianLinear(
        tau_A=float(prior["tau_A"]), tau_R=float(prior["tau_R"]), sigma2=float(prior["sigma2"]),
        min_labels_for_evidence_fit=int(config["min_labels_for_evidence_fit"]),
    )
    model.fit(
        design.matrix[indices],
        np.asarray([item["value"] for item in observations], dtype=np.float64),
        anchor_indices=design.anchor_indices,
        residual_indices=design.residual_indices,
    )
    return model


def initialize_state(
    *,
    pool_path: str | Path,
    protein_id: str,
    target: str,
    objective: str,
    state_path: str | Path,
    provenance_path: str | Path | None = None,
    results_path: str | Path | None = None,
    allow_partial: bool = False,
    candidate_keys: Iterable[tuple[str, int, str, str]] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    if objective not in {"maximize", "minimize"}:
        raise LoopStateError(f"objective must be 'maximize' or 'minimize', got {objective!r}")
    pool_input = Path(pool_path).expanduser().resolve()
    provenance_input = Path(provenance_path).expanduser().resolve() if provenance_path is not None else None
    try:
        pool = load_candidates(pool_input, protein_id, target, provenance_path=provenance_input)
    except CandidateLoadError as exc:
        raise LoopStateError(f"cannot initialize from an unverified real candidate pool: {exc}") from exc
    eligible_keys: list[list[Any]] | None = None
    if candidate_keys is not None:
        try:
            requested = {
                MutationKey(protein, position, wt, mutant).stable_key
                for protein, position, wt, mutant in candidate_keys
            }
        except (TypeError, ValueError) as exc:
            raise LoopStateError(f"candidate_keys contains an invalid mutation key: {exc}") from exc
        if not requested:
            raise LoopStateError("candidate_keys must select at least one verified candidate")
        available = set(pool.loc[:, list(MUTATION_KEY_COLUMNS)].itertuples(index=False, name=None))
        missing_keys = sorted(requested - available)
        if missing_keys:
            raise LoopStateError(f"candidate_keys contain keys outside the verified pool: {missing_keys[:3]}")
        pool = pool.loc[
            pool.loc[:, list(MUTATION_KEY_COLUMNS)].apply(tuple, axis=1).isin(requested)
        ].copy().sort_values(list(MUTATION_KEY_COLUMNS), kind="mergesort").reset_index(drop=True)
        eligible_keys = [list(key) for key in sorted(requested)]
    observations: list[dict[str, Any]] = []
    result_sources: list[dict[str, Any]] = []
    report = pd.DataFrame()
    if results_path is not None:
        valid, report = load_observations(results_path, pool)
        errors = report.loc[report["severity"].eq("error")] if not report.empty else report
        if not errors.empty and not allow_partial:
            raise LoopStateError(
                f"{results_path}: refusing initialization with {len(errors)} invalid observation row(s); "
                "use --allow-partial only after reviewing the printed row report",
                error_report=report,
            )
        observations = _normalize_observations(valid.to_dict("records"), protein_id)
        results_file = Path(results_path).expanduser().resolve()
        result_hash = _sha256_file(results_file)
        assay_ids = sorted({str(value) for value in valid["assay_id"].dropna()}) if "assay_id" in valid else []
        result_sources.append({
            "file_name": results_file.name, "sha256": result_hash,
            "accepted_rows": len(observations), "assay_ids": assay_ids,
        })
    dataset_ids, dataset_checksums = _pool_dataset_checksums(pool_input, protein_id, target)
    dataset_ids.extend(f"user_results:{source['sha256']}" for source in result_sources)
    dataset_ids.extend(f"assay:{assay_id}" for source in result_sources for assay_id in source["assay_ids"])
    dataset_checksums.update({f"user_results:{source['file_name']}": source["sha256"] for source in result_sources})
    payload: dict[str, Any] = {
        "schema_version": STATE_SCHEMA_VERSION,
        "config_sha256": _config_hash(),
        "pool_path": str(pool_input),
        "provenance_path": str(provenance_input) if provenance_input is not None else None,
        "protein_id": protein_id,
        "target": target,
        "objective": objective,
        "pool_fingerprint": _pool_fingerprint(pool, target),
        "eligible_keys": eligible_keys,
        "dataset_ids": dataset_ids,
        "dataset_checksums": dataset_checksums,
        "result_sources": result_sources,
        "observations": observations,
        "round_counter": 0,
        "round_seeds": [],
        "last_batch": [],
    }
    _save_state(state_path, payload)
    return payload, report


def _direction(payload: dict[str, Any], pool: pd.DataFrame, config: dict[str, Any]) -> DirectionResult:
    observations = payload["observations"]
    if not observations:
        return infer_direction(
            np.asarray([], dtype=float), np.asarray([], dtype=float),
            B=int(config["bootstrap_B"]), seed=int(config["seed_base"]),
            min_labels_for_direction=int(config["min_labels_for_direction"]),
        )
    anchor_name = ANCHOR_COLUMN_BY_TARGET[payload["target"]]
    key_to_anchor = {
        (str(row.protein_id), int(row.position), str(row.wt), str(row.mut)): float(getattr(row, anchor_name))
        for row in pool.loc[:, list(MUTATION_KEY_COLUMNS) + [anchor_name]].itertuples(index=False)
    }
    keys = [(item["protein_id"], item["position"], item["wt"], item["mut"]) for item in observations]
    anchors = np.asarray([key_to_anchor[key] for key in keys], dtype=np.float64)
    if payload["target"] == "function":
        clipped = np.clip(anchors, 1e-6, 1.0 - 1e-6)
        anchors = np.log(clipped) - np.log1p(-clipped)
    return infer_direction(
        np.asarray([item["value"] for item in observations], dtype=np.float64), anchors,
        B=int(config["bootstrap_B"]), seed=int(config["seed_base"]),
        min_labels_for_direction=int(config["min_labels_for_direction"]),
    )


def _round_seed(config: dict[str, Any], round_index: int) -> int:
    return int(config["seed_base"]) + round_index


def propose_state(state_path: str | Path, *, k: int | None = None, output_path: str | Path | None = None) -> pd.DataFrame:
    payload, pool, config, _, fitted = _load_session(state_path)
    design, model = fitted
    batch_k = int(config["batch_size"]) if k is None else k
    seed = _round_seed(config, payload["round_counter"])
    batch = propose_batch(
        pool,
        [
            MutationKey(item["protein_id"], item["position"], item["wt"], item["mut"])
            for item in payload["observations"]
        ],
        model,
        payload["objective"],
        batch_k,
        {
            "ucb_beta": float(config["ucb_beta"]),
            "explore_frac": float(config["explore_frac"]),
            "max_per_position": int(config["max_per_position"]),
        },
        seed,
        feature_matrix=design.matrix,
        residual_indices=design.residual_indices,
    )
    batch["data_origin"] = "REAL"
    batch["dataset_ids"] = json.dumps(payload["dataset_ids"], ensure_ascii=False, separators=(",", ":"))
    batch["dataset_checksums"] = json.dumps(payload["dataset_checksums"], sort_keys=True, separators=(",", ":"))
    if output_path is not None:
        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            batch.to_csv(out, index=False)
        except OSError as exc:
            raise LoopStateError(f"{out}: could not write proposed batch CSV: {exc}") from exc
    if not batch.empty:
        payload["round_seeds"].append(seed)
        payload["round_counter"] += 1
        payload["last_batch"] = [
            {"key": str(row.key), "rank": int(row.rank), "reason": str(row.reason), "score": float(row.score)}
            for row in batch.itertuples(index=False)
        ]
        _save_state(state_path, payload)
    return batch


def ingest_state(
    state_path: str | Path,
    results_path: str | Path,
    *,
    allow_partial: bool = False,
) -> tuple[int, pd.DataFrame]:
    payload, pool, _, _, _ = _load_session(state_path)
    valid, report = load_observations(results_path, pool)
    errors = report.loc[report["severity"].eq("error")] if not report.empty else report
    if not errors.empty and not allow_partial:
        return 0, report
    previous = {
        (row["protein_id"], row["position"], row["wt"], row["mut"])
        for row in payload["observations"]
    }
    incoming = _normalize_observations(valid.to_dict("records"), payload["protein_id"])
    duplicates = [
        (row["protein_id"], row["position"], row["wt"], row["mut"])
        for row in incoming
        if (row["protein_id"], row["position"], row["wt"], row["mut"]) in previous
    ]
    if duplicates:
        raise LoopStateError(
            f"{results_path}: contains {len(duplicates)} already-ingested mutation key(s), e.g. {duplicates[:3]}; "
            "upload only newly measured variants"
        )
    payload["observations"] = _normalize_observations(payload["observations"] + incoming, payload["protein_id"])
    result_file = Path(results_path).expanduser().resolve()
    result_hash = _sha256_file(result_file)
    assay_ids = sorted({str(value) for value in valid["assay_id"].dropna()}) if "assay_id" in valid else []
    payload["result_sources"].append({
        "file_name": result_file.name, "sha256": result_hash,
        "accepted_rows": len(incoming), "assay_ids": assay_ids,
    })
    payload["dataset_ids"] = sorted(set(
        payload["dataset_ids"] + [f"user_results:{result_hash}"] + [f"assay:{assay_id}" for assay_id in assay_ids]
    ))
    payload["dataset_checksums"][f"user_results:{result_file.name}"] = result_hash
    _save_state(state_path, payload)
    return len(incoming), report


def session_status(state_path: str | Path, *, preview_k: int = 5) -> dict[str, Any]:
    if type(preview_k) is not int or preview_k < 1:
        raise LoopStateError(f"preview_k must be a positive integer, got {preview_k!r}")
    payload, pool, config, _, fitted = _load_session(state_path)
    design, model = fitted
    direction = _direction(payload, pool, config)
    labeled_keys = [
        MutationKey(row["protein_id"], row["position"], row["wt"], row["mut"])
        for row in payload["observations"]
    ]
    labeled_set = {key.stable_key for key in labeled_keys}
    remaining_mask = ~pool.loc[:, list(MUTATION_KEY_COLUMNS)].apply(tuple, axis=1).isin(labeled_set)
    available = pool.loc[remaining_mask]
    position_capacity = int(available.groupby("position", sort=True).size().clip(upper=int(config["max_per_position"])).sum())
    preview_size = min(preview_k, position_capacity)
    if preview_size:
        preview = propose_batch(
            pool,
            labeled_keys,
            model,
            payload["objective"],
            preview_size,
            {"ucb_beta": float(config["ucb_beta"]), "explore_frac": float(config["explore_frac"]),
             "max_per_position": int(config["max_per_position"])},
            _round_seed(config, payload["round_counter"]),
            feature_matrix=design.matrix,
            residual_indices=design.residual_indices,
        )
    else:
        preview = pd.DataFrame(columns=("key", "mean", "epistemic_std", "score", "reason", "rank"))
    return {
        "data_origin": "REAL",
        "dataset_ids": payload["dataset_ids"],
        "dataset_checksums": payload["dataset_checksums"],
        "protein_id": payload["protein_id"],
        "target": payload["target"],
        "objective": payload["objective"],
        "pool_size": int(len(pool)),
        "n_labeled": len(payload["observations"]),
        "round_counter": payload["round_counter"],
        "adapter": None if model is None else {
            "tau_A": model.tau_A_, "tau_R": model.tau_R_, "sigma2": model.sigma2_,
        },
        "direction": {
            "state": direction.state, "rho": direction.rho,
            "ci_low": direction.ci_low, "ci_high": direction.ci_high,
        },
        "top_picks": [
            {"key": row.key, "reason": row.reason, "mean": None if not math.isfinite(row.mean) else float(row.mean),
             "epistemic_std": None if not math.isfinite(row.epistemic_std) else float(row.epistemic_std)}
            for row in preview.itertuples(index=False)
        ],
    }


def session_diagnostics(state_path: str | Path) -> dict[str, Any]:
    """Return real labeled residuals and posterior epistemic scales for UI plots."""
    payload, pool, _, _, fitted = _load_session(state_path)
    design, model = fitted
    if model is None:
        return {"labeled_predictions": [], "pool_epistemic_std": []}
    prediction = model.predict(design.matrix)
    row_index = {
        (str(row.protein_id), int(row.position), str(row.wt), str(row.mut)): index
        for index, row in enumerate(pool.loc[:, list(MUTATION_KEY_COLUMNS)].itertuples(index=False))
    }
    labeled_predictions = []
    for observation in payload["observations"]:
        key = (observation["protein_id"], observation["position"], observation["wt"], observation["mut"])
        index = row_index[key]
        labeled_predictions.append({
            "measured": float(observation["value"]),
            "predicted": float(prediction.mean[index]),
            "epistemic_std": float(prediction.epistemic_std[index]),
        })
    return {
        "labeled_predictions": labeled_predictions,
        "pool_epistemic_std": prediction.epistemic_std.tolist(),
    }


def export_state(state_path: str | Path, output_path: str | Path) -> Path:
    _read_json(state_path)
    source = Path(state_path).expanduser()
    target = Path(output_path).expanduser().resolve()
    if source.resolve() == target:
        raise LoopStateError("export destination must differ from the source state path")
    try:
        content = source.read_bytes()
    except OSError as exc:
        raise LoopStateError(f"{source}: could not read state for export: {exc}") from exc
    _write_atomic(target, content)
    return target
