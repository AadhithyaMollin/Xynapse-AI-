"""Provenance-validated atomic checkpoints for independent v2 work blocks."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Mapping, Sequence

from threadpoolctl import threadpool_limits


class CheckpointError(ValueError):
    """Raised for invalid block inputs or stale/untrusted checkpoints."""


@dataclass(frozen=True, slots=True)
class BlockResult:
    block_id: str
    result: Mapping[str, Any]
    checkpoint_path: str
    resumed: bool


def _canonical_json(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise CheckpointError(f"block/provenance payload is not finite JSON: {exc}") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _atomic_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = _canonical_json(payload)
    file_descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(file_descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


def _load_checkpoint(path: Path, expected: Mapping[str, Any]) -> Mapping[str, Any]:
    try:
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"checkpoint {path} is unreadable: {exc}") from exc
    if not isinstance(checkpoint, dict) or checkpoint.get("provenance_sha256") != expected["provenance_sha256"]:
        raise CheckpointError(f"checkpoint {path} provenance does not match this run")
    if checkpoint.get("block_sha256") != expected["block_sha256"]:
        raise CheckpointError(f"checkpoint {path} block payload does not match this run")
    result = checkpoint.get("result")
    if not isinstance(result, dict):
        raise CheckpointError(f"checkpoint {path} has no result mapping")
    return result


def _run_one(
    block_id: str,
    block: Mapping[str, Any],
    provenance_sha256: str,
    checkpoint_dir: str,
    block_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]],
) -> tuple[str, Mapping[str, Any], str, bool]:
    path = Path(checkpoint_dir) / f"{block_id}.json"
    expected = {
        "block_sha256": _digest(block),
        "provenance_sha256": provenance_sha256,
    }
    if path.exists():
        result = _load_checkpoint(path, expected)
        return block_id, result, str(path), True
    with threadpool_limits(limits=1):
        result = block_fn(block)
    if not isinstance(result, Mapping):
        raise CheckpointError(f"block function returned {type(result).__name__}, expected a mapping")
    payload = {
        "schema_version": 1,
        "block_id": block_id,
        **expected,
        "result": dict(result),
    }
    _atomic_write(path, payload)
    return block_id, dict(result), str(path), False


def run_checkpointed_blocks(
    blocks: Sequence[Mapping[str, Any]],
    block_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    *,
    checkpoint_dir: str | Path,
    provenance: Mapping[str, Any],
    max_workers: int = 1,
) -> tuple[BlockResult, ...]:
    """Run/resume independent blocks in stable order with atomic provenance checks."""
    if not callable(block_fn):
        raise CheckpointError("block_fn must be callable")
    if not isinstance(provenance, Mapping) or not provenance:
        raise CheckpointError("provenance must be a non-empty mapping")
    if type(max_workers) is not int or max_workers < 1:
        raise CheckpointError("max_workers must be a positive integer")
    cpu_count = os.cpu_count() or 1
    worker_limit = max(cpu_count - 2, 1)
    if max_workers > worker_limit:
        raise CheckpointError(f"max_workers={max_workers} exceeds cores-minus-two limit {worker_limit}")

    normalized: list[tuple[str, Mapping[str, Any]]] = []
    seen: set[str] = set()
    for index, raw in enumerate(blocks):
        if not isinstance(raw, Mapping):
            raise CheckpointError(f"block {index} must be a mapping")
        block = dict(raw)
        block_id = block.get("block_id")
        if not isinstance(block_id, str) or not block_id or Path(block_id).name != block_id:
            raise CheckpointError(f"block {index} must have a safe non-empty block_id")
        if block_id in seen:
            raise CheckpointError(f"duplicate block_id {block_id!r}")
        seen.add(block_id)
        normalized.append((block_id, block))

    provenance_sha256 = _digest(dict(provenance))
    tasks = [
        (block_id, block, provenance_sha256, str(checkpoint_dir), block_fn)
        for block_id, block in normalized
    ]
    if max_workers == 1:
        raw_results = [_run_one(*task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            raw_results = list(executor.map(_run_one, *zip(*tasks))) if tasks else []
    result_by_id = {
        block_id: BlockResult(block_id, result, path, resumed)
        for block_id, result, path, resumed in raw_results
    }
    return tuple(result_by_id[block_id] for block_id, _ in normalized)
