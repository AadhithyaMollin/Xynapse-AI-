"""Sealed assay simulation with strategy/evaluator separation."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .acquire import propose_strategy
from .calibration import empirical_coverage, prediction_interval
from .columns import MUTATION_KEY_COLUMNS, OBJECTIVES
from .config import ConfigError
from .direction import infer_direction
from .metrics import (
    best_found_percentile,
    discovery_curve_auc,
    enrichment_factor_vectorized,
    top_q_keys,
)
from .model import GroupedBayesianLinear, ModelFitError
from .oracle import OracleError, SealedOracle
from .schema import LoopInputError, MutationKey


class SimulationError(LoopInputError):
    """An episode cannot be evaluated without violating the simulation contract."""


@dataclass(frozen=True)
class PoolIntersection:
    candidate_pool: pd.DataFrame
    feature_matrix: np.ndarray
    keys: tuple[tuple[str, int, str, str], ...]
    n_scored: int
    n_oracle: int
    n_intersection: int
    n_scored_without_label: int
    n_labeled_without_score: int


def _normalize_key(value: Any) -> tuple[str, int, str, str]:
    if isinstance(value, MutationKey):
        if value.protein_id is None:
            raise SimulationError("pool keys must include protein_id")
        return value.stable_key
    if isinstance(value, (tuple, list)) and len(value) == 4:
        protein, position, wt, mut = value
        if not isinstance(protein, str) or isinstance(position, (bool, np.bool_)) or not isinstance(position, (int, np.integer)):
            raise SimulationError(f"invalid mutation key {value!r}")
        try:
            return MutationKey(protein, int(position), str(wt), str(mut)).stable_key
        except ValueError as exc:
            raise SimulationError(f"invalid mutation key {value!r}: {exc}") from exc
    raise SimulationError(f"unsupported mutation key type {type(value).__name__}")


def intersect_scored_pool(
    scored_pool: pd.DataFrame,
    feature_matrix: np.ndarray,
    oracle_pool_keys: Sequence[Any],
) -> PoolIntersection:
    """Intersect scored and oracle-labeled keys, preserving aligned features."""
    if not isinstance(scored_pool, pd.DataFrame):
        raise SimulationError(f"scored_pool must be a DataFrame, got {type(scored_pool).__name__}")
    missing = [column for column in MUTATION_KEY_COLUMNS if column not in scored_pool.columns]
    if missing:
        raise SimulationError(f"scored_pool is missing mutation-key columns {missing}")
    try:
        matrix = np.asarray(feature_matrix, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SimulationError(f"feature_matrix must be numeric: {exc}") from exc
    if matrix.ndim != 2 or matrix.shape[0] != len(scored_pool) or not np.isfinite(matrix).all():
        raise SimulationError(f"feature_matrix must be finite and have {len(scored_pool)} rows, got {matrix.shape}")
    scored_keys = tuple(
        _normalize_key(key) for key in scored_pool.loc[:, list(MUTATION_KEY_COLUMNS)].itertuples(index=False, name=None)
    )
    if len(set(scored_keys)) != len(scored_keys):
        raise SimulationError("scored_pool contains duplicate mutation keys")
    oracle_keys = tuple(sorted({_normalize_key(key) for key in oracle_pool_keys}))
    scored_set = set(scored_keys)
    oracle_set = set(oracle_keys)
    intersection = sorted(scored_set & oracle_set)
    scored_index = {key: index for index, key in enumerate(scored_keys)}
    selected_indices = [scored_index[key] for key in intersection]
    selected_pool = scored_pool.iloc[selected_indices].reset_index(drop=True)
    selected_matrix = matrix[selected_indices].copy()
    return PoolIntersection(
        candidate_pool=selected_pool,
        feature_matrix=selected_matrix,
        keys=tuple(intersection),
        n_scored=len(scored_keys),
        n_oracle=len(oracle_set),
        n_intersection=len(intersection),
        n_scored_without_label=len(scored_set - oracle_set),
        n_labeled_without_score=len(oracle_set - scored_set),
    )


def _fit_model(
    feature_matrix: np.ndarray,
    keys: Sequence[tuple[str, int, str, str]],
    history: Sequence[tuple[tuple[str, int, str, str], float]],
    config: Mapping[str, Any],
) -> GroupedBayesianLinear | None:
    if not history:
        return None
    index = {key: row for row, key in enumerate(keys)}
    try:
        x = np.vstack([feature_matrix[index[key]] for key, _ in history])
        y = np.asarray([value for _, value in history], dtype=np.float64)
        prior = config["default_prior"]
        return GroupedBayesianLinear(
            tau_A=float(prior["tau_A"]),
            tau_R=float(prior["tau_R"]),
            sigma2=float(prior["sigma2"]),
            min_labels_for_evidence_fit=int(config["min_labels_for_evidence_fit"]),
            optimize_evidence=True,
        ).fit(x, y, anchor_indices=(0, 1, 2), residual_indices=range(3, feature_matrix.shape[1]))
    except (KeyError, ValueError, ModelFitError) as exc:
        raise SimulationError(f"could not fit adapter from queried history: {exc}") from exc


def _safe_spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.size < 2 or right.size != left.size or np.ptp(left) == 0.0 or np.ptp(right) == 0.0:
        return None
    value = float(spearmanr(left, right).statistic)
    return value if math.isfinite(value) else None


def _oracle_relation_sign(anchor: np.ndarray, values: np.ndarray) -> int:
    rho = _safe_spearman(anchor, values)
    return -1 if rho is not None and rho < 0.0 else 1


def simulate_episode(
    assay: Any,
    strategy: str,
    config: Mapping[str, Any],
    *,
    seed: int,
    condition: str = "as_is",
    objective: str = "maximize",
    oracle: Any | None = None,
    evaluation_labels: Mapping[tuple[str, int, str, str], float] | None = None,
    calibration_sink: list[tuple[float, float, float]] | None = None,
    variance_inflation: float = 1.0,
) -> dict[str, Any]:
    """Run a sealed episode; full oracle values are reserved for evaluator metrics.

    The caller supplies a real assay object in product workflows. Test fixtures may
    call the same deterministic core directly, but no product entry point generates
    or loads fixture data. Strategy calls receive only features and queried history.
    """
    if condition not in {"as_is", "sign_flipped"}:
        raise SimulationError(f"condition must be 'as_is' or 'sign_flipped', got {condition!r}")
    if type(seed) is not int or seed < 0:
        raise SimulationError(f"seed must be a non-negative integer, got {seed!r}")
    if objective not in OBJECTIVES:
        raise SimulationError(f"objective must be one of {sorted(OBJECTIVES)}, got {objective!r}")
    data_origin = getattr(assay, "data_origin", None)
    if not isinstance(data_origin, str) or not data_origin:
        raise SimulationError("assay data_origin must be a non-empty provenance label")
    dataset_ids = tuple(sorted(set(getattr(assay, "dataset_ids", ()))))
    dataset_checksums = dict(getattr(assay, "dataset_checksums", {}))
    if data_origin == "REAL" and (not dataset_ids or not dataset_checksums):
        raise SimulationError("real assay provenance requires dataset_ids and dataset_checksums")
    base_truth = {_normalize_key(key): float(value) for key, value in assay.labels.items()}
    if any(not math.isfinite(value) for value in base_truth.values()):
        raise SimulationError("assay labels contain a non-finite value")
    base_objective = objective
    if condition == "sign_flipped":
        transformed_truth = {key: -value for key, value in base_truth.items()}
        objective = "minimize" if base_objective == "maximize" else "maximize"
    else:
        transformed_truth = base_truth
    score_truth = (
        {_normalize_key(key): float(value) for key, value in evaluation_labels.items()}
        if evaluation_labels is not None else transformed_truth
    )
    sealed = oracle if oracle is not None else SealedOracle(transformed_truth)
    try:
        intersection = intersect_scored_pool(
            assay.candidate_pool, assay.feature_matrix, sealed.pool_keys
        )
    except (AttributeError, OracleError) as exc:
        raise SimulationError(f"oracle must expose only pool_keys and query(keys): {exc}") from exc
    if intersection.n_intersection == 0:
        raise SimulationError("scored/oracle candidate intersection is empty")
    keys = intersection.keys
    matrix = intersection.feature_matrix
    candidate_pool = intersection.candidate_pool
    key_to_row = {key: row for row, key in enumerate(keys)}
    try:
        truth = np.asarray([score_truth[key] for key in keys], dtype=np.float64)
    except KeyError as exc:
        raise SimulationError(f"evaluation labels are missing intersected key {exc.args[0]}") from exc
    if not np.isfinite(truth).all():
        raise SimulationError("evaluation truth contains a non-finite value")
    top_keys = top_q_keys(keys, truth, float(config["top_q"]), objective)
    anchor = np.asarray(assay.anchor_values, dtype=np.float64)
    assay_key_to_anchor = {
        _normalize_key(key): float(value)
        for key, value in zip(
            assay.candidate_pool.loc[:, list(MUTATION_KEY_COLUMNS)].itertuples(index=False, name=None),
            anchor,
        )
    }
    anchor_values = np.asarray([assay_key_to_anchor[key] for key in keys], dtype=np.float64)
    true_sign = _oracle_relation_sign(anchor_values, truth)
    oracle_sign = true_sign

    history: list[tuple[tuple[str, int, str, str], float]] = []
    queried_keys: list[tuple[str, int, str, str]] = []
    queried_values: list[float] = []
    round_records: list[dict[str, Any]] = []
    top_key_set = set(top_keys)
    rounds = int(config["rounds"])
    batch_size = int(config["batch_size"])
    for round_index in range(rounds):
        model = _fit_model(matrix, keys, history, config)
        strategy_options: dict[str, Any] = {
            "feature_matrix": matrix,
            "residual_indices": range(3, matrix.shape[1]),
            "anchor_values": anchor_values,
        }
        if strategy == "zeroshot_oracle_sign":
            strategy_options["oracle_sign"] = oracle_sign
        proposal = propose_strategy(
            strategy,
            candidate_pool,
            [key for key, _ in history],
            model,
            objective,
            batch_size,
            dict(config),
            seed + round_index,
            **strategy_options,
        )
        if proposal.empty:
            break
        batch_keys = [
            (str(row.protein_id), int(row.position), str(row.wt), str(row.mut))
            for row in proposal.itertuples(index=False)
        ]
        if len(set(batch_keys)) != len(batch_keys) or any(key not in key_to_row for key in batch_keys):
            raise SimulationError("strategy returned duplicate or out-of-pool mutation keys")
        try:
            values = list(sealed.query(batch_keys))
        except (AttributeError, OracleError, KeyError, ValueError) as exc:
            raise SimulationError(f"oracle query failed for proposed batch: {exc}") from exc
        if len(values) != len(batch_keys):
            raise SimulationError(f"oracle returned {len(values)} values for {len(batch_keys)} queried keys")
        for key, value in zip(batch_keys, values):
            numeric = float(value)
            if not math.isfinite(numeric):
                raise SimulationError(f"oracle returned a non-finite value for {key}")
            history.append((key, numeric))
            queried_keys.append(key)
            queried_values.append(numeric)
        cumulative_queries = len(queried_keys)
        hits = sum(key in top_key_set for key in queried_keys)
        best_percentile = best_found_percentile(truth, queried_values, objective)
        post_model = _fit_model(matrix, keys, history, config)
        queried_set = set(queried_keys)
        unqueried_indices = [index for index, key in enumerate(keys) if key not in queried_set]
        unqueried_spearman: float | None = None
        interval_coverage: float | None = None
        if post_model is not None and unqueried_indices:
            prediction = post_model.predict(matrix[unqueried_indices])
            unqueried_spearman = _safe_spearman(prediction.mean, truth[unqueried_indices])
            lower, upper = prediction_interval(
                prediction.mean,
                prediction.total_variance,
                nominal=float(config["interval_nominal"]),
                variance_inflation=variance_inflation,
            )
            interval_coverage = empirical_coverage(truth[unqueried_indices], lower, upper)
            if calibration_sink is not None:
                calibration_sink.extend(
                    (float(truth[index]), float(prediction.mean[offset]), float(prediction.total_variance[offset]))
                    for offset, index in enumerate(unqueried_indices)
                )
        observed_anchor = np.asarray([assay_key_to_anchor[key] for key, _ in history], dtype=np.float64)
        direction = infer_direction(
            np.asarray([value for _, value in history]),
            observed_anchor,
            B=int(config["bootstrap_B"]),
            seed=seed + round_index,
            min_labels_for_direction=int(config["min_labels_for_direction"]),
        )
        direction_correct = None
        if direction.state == "resolved_positive":
            direction_correct = true_sign > 0
        elif direction.state == "resolved_negative":
            direction_correct = true_sign < 0
        round_records.append({
            "round": round_index + 1,
            "batch_keys": [list(key) for key in batch_keys],
            "cumulative_queries": cumulative_queries,
            "hits_in_top_q": int(hits),
            "best_value_percentile": best_percentile,
            "adapter_oracle_spearman_unqueried": unqueried_spearman,
            "interval_coverage_unqueried": interval_coverage,
            "direction_state": direction.state,
            "direction_rho": direction.rho,
            "direction_ci": list(direction.confidence_interval) if direction.confidence_interval else None,
            "direction_correct": direction_correct,
        })
    if not queried_keys:
        raise SimulationError(f"strategy {strategy!r} made no queries")
    ef = enrichment_factor_vectorized(queried_keys, top_keys, float(config["top_q"]))
    auc = discovery_curve_auc(
        [record["hits_in_top_q"] for record in round_records],
        [record["cumulative_queries"] for record in round_records],
        total_budget=round_records[-1]["cumulative_queries"],
    ) if len(round_records) > 1 else 0.0
    return {
        "data_origin": data_origin,
        "dataset_ids": list(dataset_ids),
        "dataset_checksums": dataset_checksums,
        "assay_id": assay.assay_id,
        "target": assay.target,
        "condition": condition,
        "objective": objective,
        "variance_inflation": float(variance_inflation),
        "strategy": strategy,
        "seed": seed,
        "true_direction_sign": true_sign,
        "pool": {
            "n_scored": intersection.n_scored,
            "n_oracle_labeled": intersection.n_oracle,
            "n_intersection": intersection.n_intersection,
            "n_scored_without_label": intersection.n_scored_without_label,
            "n_labeled_without_score": intersection.n_labeled_without_score,
            "top_q_count": len(top_keys),
        },
        "rounds": round_records,
        "metrics": {
            "EF@B": ef,
            "hits_in_top_q": round_records[-1]["hits_in_top_q"],
            "n_queried": len(queried_keys),
            "q": float(config["top_q"]),
            "discovery_curve_auc": auc,
            "best_found_percentile": round_records[-1]["best_value_percentile"],
            "direction_correct_final": round_records[-1]["direction_correct"],
            "interval_coverage_final": round_records[-1]["interval_coverage_unqueried"],
        },
    }
