"""Integrity-checked, resumable real-pool Lab Loop sessions."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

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
    return payload


def _load_session(path: str | Path) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any], FeatureTransformer, Any]:
    payload = _read_json(path)
    provenance_path = payload["provenance_path"]
    try:
        pool = load_candidates(
            payload["pool_path"], payload["protein_id"], payload["target"],
            provenance_path=provenance_path,
        )
    except CandidateLoadError as exc:
        raise LoopStateError(f"state pool provenance/load failed: {exc}") from exc
    observed_fingerprint = _pool_fingerprint(pool, payload["target"])
    if observed_fingerprint != payload["pool_fingerprint"]:
        raise LoopStateError(
            f"{path}: candidate pool fingerprint mismatch; state={payload['pool_fingerprint']}, "
            f"loaded={observed_fingerprint}"
        )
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
) -> tuple[dict[str, Any], pd.DataFrame]:
    if objective not in {"maximize", "minimize"}:
        raise LoopStateError(f"objective must be 'maximize' or 'minimize', got {objective!r}")
    pool_input = Path(pool_path).expanduser().resolve()
    provenance_input = Path(provenance_path).expanduser().resolve() if provenance_path is not None else None
    try:
        pool = load_candidates(pool_input, protein_id, target, provenance_path=provenance_input)
    except CandidateLoadError as exc:
        raise LoopStateError(f"cannot initialize from an unverified real candidate pool: {exc}") from exc
    observations: list[dict[str, Any]] = []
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
    payload: dict[str, Any] = {
        "schema_version": STATE_SCHEMA_VERSION,
        "config_sha256": _config_hash(),
        "pool_path": str(pool_input),
        "provenance_path": str(provenance_input) if provenance_input is not None else None,
        "protein_id": protein_id,
        "target": target,
        "objective": objective,
        "pool_fingerprint": _pool_fingerprint(pool, target),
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
    _save_state(state_path, payload)
    return len(incoming), report


def session_status(state_path: str | Path, *, preview_k: int = 5) -> dict[str, Any]:
    payload, pool, config, _, fitted = _load_session(state_path)
    design, model = fitted
    direction = _direction(payload, pool, config)
    preview = propose_batch(
        pool,
        [MutationKey(row["protein_id"], row["position"], row["wt"], row["mut"]) for row in payload["observations"]],
        model,
        payload["objective"],
        preview_k,
        {"ucb_beta": float(config["ucb_beta"]), "explore_frac": float(config["explore_frac"]),
         "max_per_position": int(config["max_per_position"])},
        _round_seed(config, payload["round_counter"]),
        feature_matrix=design.matrix,
        residual_indices=design.residual_indices,
    )
    return {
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
