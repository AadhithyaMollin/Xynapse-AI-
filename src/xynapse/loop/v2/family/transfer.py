"""Leakage-safe, source-only aligned paralog transfer features."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from xynapse.loop.columns import MUTATION_KEY_COLUMNS
from xynapse.physchem import BLOSUM62
from xynapse.schema import AA

from .align import AlignmentResult


class TransferFeatureError(ValueError):
    """Raised when transfer inputs are incomplete or violate source/target isolation."""


TRANSFER_FEATURE_NAMES = (
    "F_same",
    "F_same_obs",
    "F_pos",
    "F_pos_n",
    "F_wt_identical",
    "F_wt_blosum",
    "F_active",
)


@dataclass(frozen=True, slots=True)
class TransferFeatures:
    matrix: np.ndarray
    feature_names: tuple[str, ...]
    row_keys: tuple[tuple[str, int, str, str], ...]
    orientation_sign: int
    source_response_mean: float
    source_response_scale: float
    active_fraction: float
    alignment_sha256: str
    sha256: str


def _pool_keys(pool: pd.DataFrame, name: str) -> tuple[tuple[str, int, str, str], ...]:
    if not isinstance(pool, pd.DataFrame) or pool.empty:
        raise TransferFeatureError(f"{name} must be a non-empty DataFrame")
    missing = [column for column in MUTATION_KEY_COLUMNS if column not in pool.columns]
    if missing:
        raise TransferFeatureError(f"{name} is missing mutation key columns {missing}")
    if pool["protein_id"].astype(str).nunique() != 1:
        raise TransferFeatureError(f"{name} must contain exactly one protein")
    keys: list[tuple[str, int, str, str]] = []
    position_wt: dict[int, str] = {}
    for row_number, (protein, position, wt, mutant) in enumerate(
        pool.loc[:, list(MUTATION_KEY_COLUMNS)].itertuples(index=False, name=None)
    ):
        if not isinstance(position, (int, np.integer)) or isinstance(position, (bool, np.bool_)) or int(position) < 1:
            raise TransferFeatureError(f"{name} row {row_number}: position must be a positive one-based integer")
        if wt not in AA or mutant not in AA or wt == mutant:
            raise TransferFeatureError(f"{name} row {row_number}: invalid substitution {wt!r}>{mutant!r}")
        pos = int(position)
        previous = position_wt.setdefault(pos, str(wt))
        if previous != str(wt):
            raise TransferFeatureError(f"{name} position {pos}: conflicting wild-type residues")
        keys.append((str(protein), pos, str(wt), str(mutant)))
    if len(set(keys)) != len(keys):
        raise TransferFeatureError(f"{name} contains duplicate mutation keys")
    return tuple(keys)


def _validate_sequence(sequence: str, name: str) -> str:
    if not isinstance(sequence, str) or not sequence or sequence != sequence.upper():
        raise TransferFeatureError(f"{name} must be a non-empty uppercase amino-acid sequence")
    invalid = sorted(set(sequence) - set(AA))
    if invalid:
        raise TransferFeatureError(f"{name} contains non-canonical residues {invalid}")
    return sequence


def _spearman_sign(x: np.ndarray, y: np.ndarray) -> int:
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    rx -= rx.mean()
    ry -= ry.mean()
    denominator = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denominator <= np.finfo(np.float64).eps:
        raise TransferFeatureError("source orientation is undefined for a constant-ranked assay")
    correlation = float(rx @ ry / denominator)
    if not math.isfinite(correlation) or abs(correlation) <= 1e-12:
        raise TransferFeatureError("source orientation is ambiguous because Spearman correlation is zero")
    return 1 if correlation > 0.0 else -1


def build_transfer_features(
    source_pool: pd.DataFrame,
    source_labels: Mapping[tuple[str, int, str, str], float],
    target_pool: pd.DataFrame,
    *,
    source_sequence: str,
    target_sequence: str,
    alignment: AlignmentResult,
    source_cluster_id: str,
    target_cluster_id: str,
    min_window_identity: float = 0.35,
    window: int = 11,
    m0: float = 3.0,
) -> TransferFeatures:
    """Build target transfer columns using source assay labels and alignment only.

    Target labels are deliberately absent from the API. Input label keys must
    exactly equal the source pool keys so malformed/incomplete sources fail loudly.
    """
    source_keys = _pool_keys(source_pool, "source_pool")
    target_keys = _pool_keys(target_pool, "target_pool")
    source_id, target_id = source_keys[0][0], target_keys[0][0]
    if source_id == target_id:
        raise TransferFeatureError("source and target protein ids must differ")
    if not source_cluster_id or not target_cluster_id:
        raise TransferFeatureError("source_cluster_id and target_cluster_id must be non-empty")
    if source_cluster_id == target_cluster_id:
        raise TransferFeatureError("source and target cluster ids must differ")
    source_seq = _validate_sequence(source_sequence, "source_sequence")
    target_seq = _validate_sequence(target_sequence, "target_sequence")
    if not isinstance(alignment, AlignmentResult):
        raise TransferFeatureError("alignment must be an AlignmentResult")
    if len(alignment.target_to_source) != len(target_seq) or len(alignment.local_identity) != len(target_seq):
        raise TransferFeatureError("alignment target mapping does not match target_sequence length")
    if type(window) is not int or window < 1 or window % 2 == 0 or alignment.window != window:
        raise TransferFeatureError("window must be a positive odd integer matching alignment.window")
    if isinstance(min_window_identity, bool) or not isinstance(min_window_identity, (int, float)):
        raise TransferFeatureError("min_window_identity must be in [0, 1]")
    gate_threshold = float(min_window_identity)
    if not math.isfinite(gate_threshold) or not 0.0 <= gate_threshold <= 1.0:
        raise TransferFeatureError("min_window_identity must be in [0, 1]")
    if isinstance(m0, bool) or not isinstance(m0, (int, float)) or not math.isfinite(float(m0)) or float(m0) <= 0:
        raise TransferFeatureError("m0 must be finite and positive")

    source_position_wt: dict[int, str] = {}
    for _, position, wt, _ in source_keys:
        if position > len(source_seq) or source_seq[position - 1] != wt:
            raise TransferFeatureError(f"source pool WT mismatch at position {position}: {wt!r}")
        source_position_wt[position] = wt
    target_position_wt: dict[int, str] = {}
    for _, position, wt, _ in target_keys:
        if position > len(target_seq) or target_seq[position - 1] != wt:
            raise TransferFeatureError(f"target pool WT mismatch at position {position}: {wt!r}")
        target_position_wt[position] = wt

    expected_keys = set(source_keys)
    supplied_keys = set(source_labels)
    if supplied_keys != expected_keys:
        missing = len(expected_keys - supplied_keys)
        extra = len(supplied_keys - expected_keys)
        raise TransferFeatureError(f"source labels must exactly cover source_pool keys (missing={missing}, extra={extra})")
    try:
        values = np.asarray([source_labels[key] for key in source_keys], dtype=np.float64)
        source_esm = pd.to_numeric(source_pool["esm_llr"], errors="raise").to_numpy(dtype=np.float64)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise TransferFeatureError(f"source labels and esm_llr must be numeric: {exc}") from exc
    if not np.isfinite(values).all() or not np.isfinite(source_esm).all():
        raise TransferFeatureError("source labels and esm_llr must be finite")
    if source_esm.size != len(source_keys):
        raise TransferFeatureError("source_pool is missing esm_llr values")
    response_mean = float(np.mean(values))
    response_scale = float(np.std(values, ddof=0))
    if response_scale <= np.finfo(np.float64).eps:
        raise TransferFeatureError("source labels are constant and cannot be standardized")
    sign = _spearman_sign(source_esm, values)
    oriented = sign * (values - response_mean) / response_scale
    oriented_by_key = dict(zip(source_keys, oriented, strict=True))

    position_effects: dict[int, list[float]] = {}
    for key, effect in oriented_by_key.items():
        position_effects.setdefault(key[1], []).append(float(effect))
    position_means = {
        position: float(np.mean(effects)) for position, effects in position_effects.items()
    }
    source_position_n = {position: len(effects) for position, effects in position_effects.items()}

    rows = np.zeros((len(target_keys), len(TRANSFER_FEATURE_NAMES)), dtype=np.float64)
    alignment_payload = {
        "target_to_source": list(alignment.target_to_source),
        "local_identity": list(alignment.local_identity),
        "window": alignment.window,
        "global_identity": alignment.global_identity,
        "coverage": alignment.coverage,
    }
    alignment_hash = hashlib.sha256(
        json.dumps(alignment_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    source_position_by_variant = {
        (key[1], key[3]): key for key in source_keys
    }

    for row_index, (_, target_pos, target_wt, target_mut) in enumerate(target_keys):
        source_pos = alignment.target_to_source[target_pos - 1]
        local_identity = alignment.local_identity[target_pos - 1]
        if source_pos is None or local_identity < gate_threshold:
            continue
        if source_pos < 1 or source_pos > len(source_seq):
            raise TransferFeatureError(f"alignment maps target position {target_pos} outside source_sequence")
        source_wt = source_seq[source_pos - 1]
        if target_position_wt[target_pos] != target_wt:
            raise TransferFeatureError(f"target pool WT mismatch at position {target_pos}")
        rows[row_index, 4] = float(source_wt == target_wt)
        rows[row_index, 5] = float(BLOSUM62[source_wt, target_wt])
        rows[row_index, 6] = 1.0
        position_n = source_position_n.get(source_pos, 0)
        if position_n:
            rows[row_index, 2] = (position_n / (position_n + float(m0))) * position_means[source_pos]
            rows[row_index, 3] = math.log1p(position_n)
        exact_key = source_position_by_variant.get((source_pos, target_mut))
        if exact_key is not None:
            rows[row_index, 0] = oriented_by_key[exact_key]
            rows[row_index, 1] = 1.0

    if not np.isfinite(rows).all():
        raise TransferFeatureError("transfer feature construction produced non-finite values")
    digest = hashlib.sha256()
    digest.update(np.asarray(rows, dtype="<f8").tobytes(order="C"))
    digest.update(json.dumps(target_keys, separators=(",", ":")).encode("utf-8"))
    digest.update(alignment_hash.encode("ascii"))
    digest.update(json.dumps(TRANSFER_FEATURE_NAMES, separators=(",", ":")).encode("utf-8"))
    rows.setflags(write=False)
    return TransferFeatures(
        matrix=rows,
        feature_names=TRANSFER_FEATURE_NAMES,
        row_keys=target_keys,
        orientation_sign=sign,
        source_response_mean=response_mean,
        source_response_scale=response_scale,
        active_fraction=float(np.mean(rows[:, 6])),
        alignment_sha256=alignment_hash,
        sha256=digest.hexdigest(),
    )
