"""Sealed label oracle used by the deterministic benchmark simulator."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .schema import LoopInputError, MutationKey, parse_mutation


class OracleError(LoopInputError):
    """Invalid oracle pool, label, or query."""


def _key(value: Any, *, protein_id: str | None = None) -> tuple[str, int, str, str]:
    if isinstance(value, MutationKey):
        if value.protein_id is None and protein_id is None:
            raise OracleError("protein_id is required for a standalone MutationKey")
        return (value.protein_id or protein_id or "", value.position, value.wt, value.mut)
    if isinstance(value, str):
        try:
            parsed = parse_mutation(value, protein_id=protein_id)
        except ValueError as exc:
            raise OracleError(f"invalid mutation key {value!r}: {exc}") from exc
        if parsed.protein_id is None:
            raise OracleError("protein_id is required to resolve mutation strings")
        return parsed.stable_key
    if isinstance(value, (tuple, list)) and len(value) == 4:
        protein, position, wt, mutant = value
        if not isinstance(protein, str) or isinstance(position, (bool, np.bool_)) or not isinstance(position, (int, np.integer)):
            raise OracleError(f"invalid four-field mutation key {value!r}")
        try:
            return MutationKey(protein, int(position), str(wt), str(mutant)).stable_key
        except ValueError as exc:
            raise OracleError(f"invalid mutation key {value!r}: {exc}") from exc
    raise OracleError(f"unsupported mutation key type {type(value).__name__}")


class SealedOracle:
    """Privately stores oracle labels and exposes only keys and explicit queries."""

    __slots__ = ("__pool_keys", "__labels")
    _FORBIDDEN_NAMES = frozenset({
        "labels", "values", "_labels", "__labels", "_SealedOracle__labels",
        "_pool_keys", "__pool_keys", "_SealedOracle__pool_keys",
    })

    def __init__(self, labels: Mapping[Any, float]) -> None:
        if not isinstance(labels, Mapping) or not labels:
            raise OracleError("labels must be a non-empty mutation-key mapping")
        normalized: dict[tuple[str, int, str, str], float] = {}
        for raw_key, raw_value in labels.items():
            key = _key(raw_key)
            if key in normalized:
                raise OracleError(f"duplicate oracle mutation key {key}")
            try:
                value = float(raw_value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise OracleError(f"oracle value for {key} must be numeric: {exc}") from exc
            if not math.isfinite(value):
                raise OracleError(f"oracle value for {key} must be finite, got {raw_value!r}")
            normalized[key] = value
        object.__setattr__(self, "_SealedOracle__pool_keys", tuple(sorted(normalized)))
        object.__setattr__(self, "_SealedOracle__labels", normalized)

    def __getattribute__(self, name: str) -> Any:
        if name in SealedOracle._FORBIDDEN_NAMES:
            raise AttributeError(f"SealedOracle does not expose {name!r}")
        return object.__getattribute__(self, name)

    @property
    def pool_keys(self) -> tuple[tuple[str, int, str, str], ...]:
        """Stable, sorted keys for which labels are available."""
        return object.__getattribute__(self, "_SealedOracle__pool_keys")

    def query(self, keys: Sequence[Any]) -> list[float]:
        """Reveal only the values corresponding to the explicitly queried keys."""
        if isinstance(keys, (str, bytes)) or not isinstance(keys, Sequence):
            raise OracleError("query keys must be a sequence of mutation keys")
        label_map = object.__getattribute__(self, "_SealedOracle__labels")
        result: list[float] = []
        for position, raw_key in enumerate(keys):
            key = _key(raw_key)
            if key not in label_map:
                raise OracleError(f"query key at index {position} is not in the oracle pool: {key}")
            result.append(label_map[key])
        return result
