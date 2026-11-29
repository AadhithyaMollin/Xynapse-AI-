"""Deterministic, diversity-aware greedy acquisition and baseline registry."""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd

from .columns import MUTATION_KEY_COLUMNS, OBJECTIVES
from .model import GroupedBayesianLinear, ModelFitError
from .schema import LoopInputError, MutationKey, format_mutation, parse_mutation


class AcquisitionError(LoopInputError):
    """The candidate pool or acquisition request violates the contract."""


_OUTPUT_COLUMNS = (
    "key", "mean", "epistemic_std", "score", "reason", "rank",
    "protein_id", "position", "wt", "mut",
)
_KEY_FIELDS = tuple(MUTATION_KEY_COLUMNS)
_ANCHOR_FEATURE_NAMES = {"ddg_pred", "logit_p_impact", "esm_llr", "p_impact"}


def _stable_key(value: object, *, default_protein: str | None = None) -> tuple[str, int, str, str]:
    if isinstance(value, MutationKey):
        if value.protein_id is None and default_protein is None:
            raise AcquisitionError("a protein_id is required for a standalone MutationKey")
        return (value.protein_id or str(default_protein), value.position, value.wt, value.mut)
    if isinstance(value, str):
        try:
            parsed = parse_mutation(value, protein_id=default_protein)
        except ValueError as exc:
            raise AcquisitionError(f"invalid labeled mutation key {value!r}: {exc}") from exc
        if parsed.protein_id is None:
            raise AcquisitionError("a protein_id is required to resolve labeled mutation strings")
        return parsed.stable_key
    if isinstance(value, (tuple, list)) and len(value) == 4:
        protein, position, wt, mutant = value
        if not isinstance(protein, str) or isinstance(position, (bool, np.bool_)) or not isinstance(position, (int, np.integer)):
            raise AcquisitionError(f"invalid labeled mutation key {value!r}: protein and integer position are required")
        try:
            parsed = MutationKey(protein, int(position), str(wt), str(mutant))
        except (TypeError, ValueError, OverflowError) as exc:
            raise AcquisitionError(f"invalid labeled mutation key {value!r}: {exc}") from exc
        return parsed.stable_key
    raise AcquisitionError(f"labeled keys must be MutationKey, mutation string, or four-field key, got {value!r}")


def _validate_pool(pool: pd.DataFrame) -> tuple[list[tuple[str, int, str, str]], str]:
    if not isinstance(pool, pd.DataFrame):
        raise AcquisitionError(f"pool must be a pandas DataFrame, got {type(pool).__name__}")
    missing = [column for column in _KEY_FIELDS if column not in pool.columns]
    if missing:
        raise AcquisitionError(f"candidate pool is missing mutation-key columns {missing}")
    if pool.empty:
        raise AcquisitionError("candidate pool contains no candidates")
    keys: list[tuple[str, int, str, str]] = []
    seen: set[tuple[str, int, str, str]] = set()
    for row_number, row in enumerate(pool.loc[:, list(_KEY_FIELDS)].itertuples(index=False, name=None)):
        protein, position, wt, mutant = row
        if not isinstance(protein, str) or not protein.strip():
            raise AcquisitionError(f"candidate row {row_number}: protein_id must be a non-empty string")
        if isinstance(position, (bool, np.bool_)) or not isinstance(position, (int, np.integer)) or int(position) < 1:
            raise AcquisitionError(f"candidate row {row_number}: position must be a positive 1-based integer, got {position!r}")
        try:
            key = MutationKey(protein, int(position), str(wt), str(mutant)).stable_key
        except ValueError as exc:
            raise AcquisitionError(f"candidate row {row_number}: invalid mutation key: {exc}") from exc
        if key in seen:
            raise AcquisitionError(f"candidate pool contains duplicate mutation key {key}")
        seen.add(key)
        keys.append(key)
    proteins = sorted({key[0] for key in keys})
    if len(proteins) != 1:
        raise AcquisitionError(f"candidate pool must contain one protein, found {proteins}")
    return keys, proteins[0]


def _feature_matrix(
    pool: pd.DataFrame,
    *,
    model: GroupedBayesianLinear | None,
    feature_matrix: np.ndarray | None,
    residual_indices: Iterable[int] | None,
) -> tuple[np.ndarray, tuple[int, ...], tuple[str, ...]]:
    if feature_matrix is None:
        feature_names = tuple(column for column in pool.columns if column not in _KEY_FIELDS)
        if not feature_names:
            raise AcquisitionError("candidate pool has no standardized feature columns")
        try:
            matrix = pool.loc[:, list(feature_names)].to_numpy(dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise AcquisitionError(f"candidate feature columns must be numeric: {exc}") from exc
    else:
        try:
            matrix = np.asarray(feature_matrix, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise AcquisitionError(f"feature_matrix must be numeric: {exc}") from exc
        feature_names = tuple(f"feature_{index}" for index in range(matrix.shape[1])) if matrix.ndim == 2 else ()
    if matrix.ndim != 2 or matrix.shape[0] != len(pool) or matrix.shape[1] == 0:
        raise AcquisitionError(
            f"feature matrix must have shape ({len(pool)}, n_features>0), got {matrix.shape}"
        )
    if not np.isfinite(matrix).all():
        row, column = np.argwhere(~np.isfinite(matrix))[0]
        raise AcquisitionError(f"candidate feature matrix contains a non-finite value at row {row}, column {column}")
    if model is not None and getattr(model, "fitted_", False) and matrix.shape[1] != model.n_features_in_:
        raise AcquisitionError(
            f"candidate feature count ({matrix.shape[1]}) does not match fitted model ({model.n_features_in_})"
        )

    if residual_indices is not None:
        raw_residual = tuple(residual_indices)
        if any(not isinstance(index, (int, np.integer)) or isinstance(index, (bool, np.bool_)) for index in raw_residual):
            raise AcquisitionError("residual feature indices must be integer column positions")
        residual = tuple(int(index) for index in raw_residual)
    elif model is not None and getattr(model, "fitted_", False):
        residual = tuple(model.residual_indices_)
    else:
        inferred = tuple(index for index, name in enumerate(feature_names) if name not in _ANCHOR_FEATURE_NAMES)
        residual = inferred if inferred else tuple(range(matrix.shape[1]))
    if any(index < 0 or index >= matrix.shape[1] for index in residual) or len(set(residual)) != len(residual):
        raise AcquisitionError(f"residual feature indices are invalid for {matrix.shape[1]} columns: {residual}")
    if not residual and (model is None or not getattr(model, "fitted_", False) or getattr(model, "n_labels_", 0) == 0):
        raise AcquisitionError("cold-start diversity requires at least one residual feature")
    return matrix, residual, feature_names


def _validate_request(objective: str, k: int, config: dict, seed: int) -> tuple[float, float, int]:
    if not isinstance(objective, str) or objective not in OBJECTIVES:
        raise AcquisitionError(f"objective must be one of {sorted(OBJECTIVES)}, got {objective!r}")
    if type(k) is not int or k < 1:
        raise AcquisitionError(f"k must be a positive integer, got {k!r}")
    if type(seed) is not int or seed < 0:
        raise AcquisitionError(f"seed must be a non-negative integer, got {seed!r}")
    if not isinstance(config, dict):
        raise AcquisitionError(f"config must be a mapping, got {type(config).__name__}")
    try:
        beta = float(config["ucb_beta"])
        explore = float(config["explore_frac"])
        cap = config["max_per_position"]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise AcquisitionError(f"config must provide numeric ucb_beta, explore_frac, and max_per_position: {exc}") from exc
    if not math.isfinite(beta) or beta < 0.0:
        raise AcquisitionError(f"ucb_beta must be finite and non-negative, got {beta!r}")
    if not math.isfinite(explore) or not 0.0 <= explore <= 1.0:
        raise AcquisitionError(f"explore_frac must be finite and in [0, 1], got {explore!r}")
    if type(cap) is not int or cap < 1:
        raise AcquisitionError(f"max_per_position must be a positive integer, got {cap!r}")
    return beta, explore, cap


def _squared_distances(matrix: np.ndarray, point: np.ndarray) -> np.ndarray:
    delta = matrix - point
    return np.einsum("ij,ij->i", delta, delta, optimize=True)


def _cold_start(
    keys: list[tuple[str, int, str, str]],
    positions: list[int],
    matrix: np.ndarray,
    candidates: list[int],
    k: int,
    max_per_position: int,
) -> list[tuple[int, float]]:
    if not candidates:
        return []
    # Squared Euclidean distance defines the medoid; its exact minimizer is
    # the candidate nearest the pool centroid and avoids an O(n^2) matrix.
    candidate_matrix = matrix[candidates]
    centroid = candidate_matrix.mean(axis=0)
    centroid_distance = _squared_distances(candidate_matrix, centroid)
    medoid_local = min(range(len(candidates)), key=lambda index: (float(centroid_distance[index]), keys[candidates[index]]))

    selected: list[int] = []
    selection_scores: list[float] = []
    position_counts: dict[int, int] = {}
    min_distance = np.full(len(keys), np.inf, dtype=np.float64)
    remaining = set(candidates)
    while remaining and len(selected) < k:
        if not selected:
            chosen = candidates[medoid_local]
            score = 0.0
        else:
            uncovered = {
                index for index in remaining
                if position_counts.get(positions[index], 0) == 0
            }
            eligible = uncovered if uncovered else remaining
            chosen = min(eligible, key=lambda index: (-float(min_distance[index]), keys[index]))
            score = float(min_distance[chosen])
        if position_counts.get(positions[chosen], 0) >= max_per_position:
            remaining.remove(chosen)
            continue
        selected.append(chosen)
        selection_scores.append(score)
        position_counts[positions[chosen]] = position_counts.get(positions[chosen], 0) + 1
        remaining.remove(chosen)
        new_distances = _squared_distances(matrix, matrix[chosen])
        min_distance = np.minimum(min_distance, new_distances)
        remaining = {
            index for index in remaining
            if position_counts.get(positions[index], 0) < max_per_position
        }
    return list(zip(selected, selection_scores))


def _key_from_any(value: object, *, protein_id: str) -> tuple[str, int, str, str]:
    return _stable_key(value, default_protein=protein_id)


def propose_batch(
    pool: pd.DataFrame,
    labeled_keys: Iterable[object],
    model: GroupedBayesianLinear | None,
    objective: str,
    k: int,
    config: dict,
    seed: int,
    *,
    feature_matrix: np.ndarray | None = None,
    residual_indices: Iterable[int] | None = None,
) -> pd.DataFrame:
    """Select a diverse cold-start or posterior-greedy batch.

    ``pool`` must contain the four mutation-key columns and, unless supplied
    separately, standardized feature-design columns from ``FeatureTransformer``.
    The output ``key`` is the mutation token (for example, ``R130G``); the
    accompanying key fields preserve the complete stable key for CSV export.
    """
    beta, explore_fraction, max_per_position = _validate_request(objective, k, config, seed)
    keys, protein_id = _validate_pool(pool)
    matrix, residual, _ = _feature_matrix(
        pool, model=model, feature_matrix=feature_matrix, residual_indices=residual_indices
    )
    positions = [key[1] for key in keys]
    labeled = {_key_from_any(value, protein_id=protein_id) for value in labeled_keys}
    unknown = sorted(labeled - set(keys))
    if unknown:
        raise AcquisitionError(f"labeled mutation keys are not in the candidate pool: {unknown[:3]}")
    candidate_indices = [index for index, key in enumerate(keys) if key not in labeled]
    candidate_indices.sort(key=keys.__getitem__)
    batch_size = min(k, len(candidate_indices))
    if batch_size == 0:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)
    position_availability: dict[int, int] = {}
    for index in candidate_indices:
        position_availability[positions[index]] = position_availability.get(positions[index], 0) + 1
    position_capacity = sum(min(count, max_per_position) for count in position_availability.values())
    if position_capacity < batch_size:
        raise AcquisitionError(
            f"requested batch size {batch_size} exceeds max_per_position capacity {position_capacity}; "
            "increase the cap or request a smaller batch"
        )

    cold = model is None or not getattr(model, "fitted_", False) or getattr(model, "n_labels_", 0) == 0
    if cold:
        selected = _cold_start(
            keys, positions, matrix[:, residual], candidate_indices, batch_size, max_per_position
        )
        records = []
        for rank, (index, score) in enumerate(selected, start=1):
            key = keys[index]
            records.append({
                "key": format_mutation(MutationKey(None, key[1], key[2], key[3])),
                "mean": math.nan,
                "epistemic_std": math.nan,
                "score": score,
                "reason": "cold_start",
                "rank": rank,
                "protein_id": key[0], "position": key[1], "wt": key[2], "mut": key[3],
            })
        return pd.DataFrame.from_records(records, columns=_OUTPUT_COLUMNS)

    try:
        prediction = model.predict(matrix)
    except ModelFitError as exc:
        raise AcquisitionError(f"fitted adapter could not score the candidate pool: {exc}") from exc
    covariance = model.posterior_covariance_.copy()
    sigma2 = float(model.sigma2_)
    exploit_target = batch_size - min(batch_size, int(math.ceil(explore_fraction * k)))
    explore_target = batch_size - exploit_target
    sign = 1.0 if objective == "maximize" else -1.0
    position_counts: dict[int, int] = {}
    remaining = set(candidate_indices)
    selected_records: list[dict[str, object]] = []

    for reason, target_count in (("exploit", exploit_target), ("explore", explore_target)):
        for _ in range(target_count):
            eligible = [
                index for index in remaining
                if position_counts.get(positions[index], 0) < max_per_position
            ]
            if not eligible:
                break
            epistemic = np.einsum("ij,jk,ik->i", matrix, covariance, matrix, optimize=True)
            epistemic = np.maximum(epistemic, 0.0)
            std = np.sqrt(epistemic)
            if reason == "exploit":
                scores = sign * prediction.mean + beta * std
            else:
                scores = std
            chosen = min(eligible, key=lambda index: (-float(scores[index]), keys[index]))
            key = keys[chosen]
            selected_records.append({
                "key": format_mutation(MutationKey(None, key[1], key[2], key[3])),
                "mean": float(prediction.mean[chosen]),
                "epistemic_std": float(std[chosen]),
                "score": float(scores[chosen]),
                "reason": reason,
                "rank": len(selected_records) + 1,
                "protein_id": key[0], "position": key[1], "wt": key[2], "mut": key[3],
            })
            remaining.remove(chosen)
            position_counts[positions[chosen]] = position_counts.get(positions[chosen], 0) + 1
            phi = matrix[chosen]
            sigma_phi = covariance @ phi
            denominator = sigma2 + float(phi @ sigma_phi)
            if not math.isfinite(denominator) or denominator <= 0.0:
                raise AcquisitionError(f"posterior update denominator is invalid for candidate {key}")
            covariance -= np.outer(sigma_phi, sigma_phi) / denominator
            covariance = (covariance + covariance.T) * 0.5

    return pd.DataFrame.from_records(selected_records, columns=_OUTPUT_COLUMNS)


STRATEGY_REGISTRY = frozenset({
    "random",
    "zeroshot_oracle_sign",
    "zeroshot_naive_sign",
    "adaptive_greedy",
    "max_variance",
    "adaptive_ucb",
    "adaptive_full",
})


def _static_anchor_strategy(
    pool: pd.DataFrame,
    labeled_keys: Iterable[object],
    objective: str,
    k: int,
    config: dict,
    seed: int,
    *,
    anchor_values: np.ndarray | None,
    relation_sign: int,
) -> pd.DataFrame:
    _validate_request(objective, k, config, seed)
    keys, protein_id = _validate_pool(pool)
    if anchor_values is None:
        raise AcquisitionError("zero-shot strategies require anchor_values aligned with the pool")
    try:
        anchors = np.asarray(anchor_values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AcquisitionError(f"anchor_values must be numeric: {exc}") from exc
    if anchors.size != len(keys) or not np.isfinite(anchors).all():
        raise AcquisitionError(f"anchor_values must contain {len(keys)} finite values aligned to pool rows")
    labeled = {_key_from_any(value, protein_id=protein_id) for value in labeled_keys}
    unknown = sorted(labeled - set(keys))
    if unknown:
        raise AcquisitionError(f"labeled mutation keys are not in the candidate pool: {unknown[:3]}")
    sign = (1.0 if objective == "maximize" else -1.0) * relation_sign
    candidates = [index for index, key in enumerate(keys) if key not in labeled]
    candidates.sort(key=lambda index: (-sign * float(anchors[index]), keys[index]))
    selected = candidates[:min(k, len(candidates))]
    records = []
    for rank, index in enumerate(selected, start=1):
        key = keys[index]
        records.append({
            "key": format_mutation(MutationKey(None, key[1], key[2], key[3])),
            "mean": float(anchors[index]),
            "epistemic_std": math.nan,
            "score": float(sign * anchors[index]),
            "reason": "exploit",
            "rank": rank,
            "protein_id": key[0], "position": key[1], "wt": key[2], "mut": key[3],
        })
    return pd.DataFrame.from_records(records, columns=_OUTPUT_COLUMNS)


def propose_strategy(
    strategy: str,
    pool: pd.DataFrame,
    labeled_keys: Iterable[object],
    model: GroupedBayesianLinear | None,
    objective: str,
    k: int,
    config: dict,
    seed: int,
    *,
    feature_matrix: np.ndarray | None = None,
    residual_indices: Iterable[int] | None = None,
    anchor_values: np.ndarray | None = None,
    oracle_sign: int | None = None,
) -> pd.DataFrame:
    """Run one registered benchmark strategy using the shared result schema.

    The simulator must calculate and supply ``oracle_sign`` for the deliberately
    favorable oracle-sign baseline. This function never reads oracle labels.
    The naive baseline assumes a positive anchor-to-assay relation.
    """
    if strategy not in STRATEGY_REGISTRY:
        raise AcquisitionError(f"unknown strategy {strategy!r}; expected one of {sorted(STRATEGY_REGISTRY)}")
    beta, explore_fraction, max_per_position = _validate_request(objective, k, config, seed)
    if strategy == "zeroshot_naive_sign":
        return _static_anchor_strategy(
            pool, labeled_keys, objective, k, config, seed,
            anchor_values=anchor_values, relation_sign=1,
        )
    if strategy == "zeroshot_oracle_sign":
        if type(oracle_sign) is not int or oracle_sign not in (-1, 1):
            raise AcquisitionError("zeroshot_oracle_sign requires oracle_sign equal to -1 or +1")
        return _static_anchor_strategy(
            pool, labeled_keys, objective, k, config, seed,
            anchor_values=anchor_values, relation_sign=oracle_sign,
        )
    if strategy == "random":
        keys, protein_id = _validate_pool(pool)
        labeled = {_key_from_any(value, protein_id=protein_id) for value in labeled_keys}
        unknown = sorted(labeled - set(keys))
        if unknown:
            raise AcquisitionError(f"labeled mutation keys are not in the candidate pool: {unknown[:3]}")
        candidates = sorted((index for index, key in enumerate(keys) if key not in labeled), key=keys.__getitem__)
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(candidates))[:min(k, len(candidates))]
        records = []
        for rank, offset in enumerate(order, start=1):
            key = keys[candidates[int(offset)]]
            records.append({
                "key": format_mutation(MutationKey(None, key[1], key[2], key[3])),
                "mean": math.nan, "epistemic_std": math.nan, "score": math.nan,
                "reason": "explore", "rank": rank,
                "protein_id": key[0], "position": key[1], "wt": key[2], "mut": key[3],
            })
        return pd.DataFrame.from_records(records, columns=_OUTPUT_COLUMNS)

    if strategy == "adaptive_greedy":
        strategy_config = {**config, "ucb_beta": 0.0, "explore_frac": 0.0, "max_per_position": 2**31 - 1}
    elif strategy == "max_variance":
        if model is None or not getattr(model, "fitted_", False) or getattr(model, "n_labels_", 0) == 0:
            raise AcquisitionError("max_variance requires a fitted adapter with at least one label")
        strategy_config = {**config, "ucb_beta": 0.0, "explore_frac": 1.0, "max_per_position": 2**31 - 1}
    elif strategy == "adaptive_ucb":
        strategy_config = {**config, "max_per_position": 2**31 - 1}
    else:
        strategy_config = {"ucb_beta": beta, "explore_frac": explore_fraction,
                           "max_per_position": max_per_position}
    return propose_batch(
        pool, labeled_keys, model, objective, k, strategy_config, seed,
        feature_matrix=feature_matrix, residual_indices=residual_indices,
    )
