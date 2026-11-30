"""Registered Lab Loop metrics and deterministic aggregation helpers."""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.stats import wilcoxon

from .columns import OBJECTIVES
from .schema import LoopInputError, MutationKey


class MetricError(LoopInputError):
    """Metric inputs violate the preregistered evaluation contract."""


def _probability(q: float) -> float:
    if isinstance(q, bool) or not isinstance(q, (int, float, np.number)):
        raise MetricError(f"q must be strictly between 0 and 1, got {q!r}")
    value = float(q)
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise MetricError(f"q must be strictly between 0 and 1, got {q!r}")
    return value


def _stable_key(value: Any) -> tuple[str, int, str, str]:
    if isinstance(value, MutationKey):
        if value.protein_id is None:
            raise MetricError("mutation key must include protein_id")
        return value.stable_key
    if isinstance(value, (tuple, list)) and len(value) == 4:
        protein, position, wt, mut = value
        if not isinstance(protein, str) or isinstance(position, (bool, np.bool_)) or not isinstance(position, (int, np.integer)):
            raise MetricError(f"invalid mutation key {value!r}")
        try:
            return MutationKey(protein, int(position), str(wt), str(mut)).stable_key
        except ValueError as exc:
            raise MetricError(f"invalid mutation key {value!r}: {exc}") from exc
    raise MetricError(f"unsupported mutation key type {type(value).__name__}")


def _finite_values(values: Any, name: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MetricError(f"{name} must be a numeric vector: {exc}") from exc
    if not np.isfinite(array).all():
        row = int(np.flatnonzero(~np.isfinite(array))[0])
        raise MetricError(f"{name} contains a non-finite value at row {row}")
    return array


def top_q_keys(
    keys: Sequence[Any],
    values: Any,
    q: float,
    objective: str,
) -> tuple[tuple[str, int, str, str], ...]:
    """Return the objective-optimal ``ceil(q*n)`` stable keys from a pool."""
    fraction = _probability(q)
    if objective not in OBJECTIVES:
        raise MetricError(f"objective must be one of {sorted(OBJECTIVES)}, got {objective!r}")
    numeric = _finite_values(values, "values")
    normalized_keys = tuple(_stable_key(key) for key in keys)
    if not normalized_keys:
        raise MetricError("top-q pool contains no keys")
    if len(normalized_keys) != numeric.size:
        raise MetricError(f"keys and values lengths differ: {len(normalized_keys)} and {numeric.size}")
    if len(set(normalized_keys)) != len(normalized_keys):
        raise MetricError("top-q pool contains duplicate mutation keys")
    sign = 1.0 if objective == "maximize" else -1.0
    order = sorted(range(len(normalized_keys)), key=lambda index: (-sign * float(numeric[index]), normalized_keys[index]))
    count = max(1, int(math.ceil(fraction * len(order))))
    return tuple(normalized_keys[index] for index in order[:count])


def enrichment_factor_vectorized(queried_keys: Sequence[Any], top_keys: Sequence[Any], q: float) -> float:
    fraction = _probability(q)
    queried = tuple(_stable_key(key) for key in queried_keys)
    top = {_stable_key(key) for key in top_keys}
    if not queried:
        raise MetricError("EF is undefined when no candidates have been queried")
    if len(set(queried)) != len(queried):
        raise MetricError("queried keys contain duplicates")
    hits = sum(key in top for key in queried)
    return float((hits / len(queried)) / fraction)


def enrichment_factor_naive(queried_keys: Sequence[Any], top_keys: Sequence[Any], q: float) -> float:
    fraction = _probability(q)
    queried = tuple(_stable_key(key) for key in queried_keys)
    top = tuple(_stable_key(key) for key in top_keys)
    if not queried:
        raise MetricError("EF is undefined when no candidates have been queried")
    if len(set(queried)) != len(queried):
        raise MetricError("queried keys contain duplicates")
    hits = 0
    for queried_key in queried:
        for top_key in top:
            if queried_key == top_key:
                hits += 1
                break
    return float((hits / len(queried)) / fraction)


def best_found_percentile(pool_values: Any, queried_values: Any, objective: str) -> float:
    if objective not in OBJECTIVES:
        raise MetricError(f"objective must be one of {sorted(OBJECTIVES)}, got {objective!r}")
    pool = _finite_values(pool_values, "pool_values")
    queried = _finite_values(queried_values, "queried_values")
    if pool.size == 0 or queried.size == 0:
        raise MetricError("best-found percentile requires non-empty pool and queried values")
    if np.any(~np.isin(queried, pool)):
        raise MetricError("queried values must come from the oracle pool")
    oriented_pool = pool if objective == "maximize" else -pool
    oriented_best = float(np.max(queried) if objective == "maximize" else -np.min(queried))
    return float(np.mean(oriented_pool <= oriented_best))


def discovery_curve_auc(cumulative_hits: Any, cumulative_queries: Any, total_budget: int) -> float:
    hits = _finite_values(cumulative_hits, "cumulative_hits")
    queries = _finite_values(cumulative_queries, "cumulative_queries")
    if hits.size != queries.size or hits.size < 2:
        raise MetricError("discovery curve requires aligned hit/query vectors with at least two points")
    if type(total_budget) is not int or total_budget < 1:
        raise MetricError(f"total_budget must be a positive integer, got {total_budget!r}")
    if np.any(np.diff(queries) < 0) or np.any(np.diff(hits) < 0):
        raise MetricError("cumulative queries and hits must be non-decreasing")
    x = queries / total_budget
    y = hits / np.maximum(queries, 1.0)
    return float(np.sum((y[:-1] + y[1:]) * 0.5 * np.diff(x)))


def bootstrap_mean_interval(values: Iterable[float], *, B: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    sample = _finite_values(list(values), "bootstrap values")
    if sample.size == 0:
        raise MetricError("bootstrap interval requires at least one value")
    if type(B) is not int or B < 1 or type(seed) is not int or seed < 0:
        raise MetricError("B must be positive and seed must be a non-negative integer")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, sample.size, size=(B, sample.size))
    means = sample[draws].mean(axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    return float(sample.mean()), float(low), float(high)


def aggregate_episode_metrics(
    episodes: Sequence[dict[str, Any]],
    *,
    bootstrap_B: int,
    seed: int,
) -> dict[str, Any]:
    """Aggregate per-seed EF by assay/condition/strategy and assay-level wins."""
    if not episodes:
        raise MetricError("cannot aggregate an empty episode collection")
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for episode in episodes:
        key = (str(episode["assay_id"]), str(episode["condition"]), str(episode["strategy"]))
        grouped.setdefault(key, []).append(episode)
    by_assay: list[dict[str, Any]] = []
    for key in sorted(grouped):
        assay_id, condition, strategy = key
        group = sorted(grouped[key], key=lambda row: int(row["seed"]))
        mean, low, high = bootstrap_mean_interval(
            [row["metrics"]["EF@B"] for row in group], B=bootstrap_B, seed=seed
        )
        by_assay.append({
            "assay_id": assay_id, "condition": condition, "strategy": strategy,
            "n_seeds": len(group), "EF@B_mean": mean, "EF@B_ci_low": low, "EF@B_ci_high": high,
        })
    comparisons: dict[str, dict[str, int]] = {}
    wilcoxon_results: dict[str, Any] = {}
    conditions = sorted({str(episode["condition"]) for episode in episodes})
    assays = sorted({str(episode["assay_id"]) for episode in episodes})
    for condition in conditions:
        for baseline in ("random", "zeroshot_oracle_sign"):
            outcomes = {"wins": 0, "ties": 0, "losses": 0}
            differences: list[float] = []
            for assay in assays:
                lookup = {
                    row["strategy"]: row["EF@B_mean"] for row in by_assay
                    if row["assay_id"] == assay and row["condition"] == condition
                }
                if "adaptive_full" not in lookup or baseline not in lookup:
                    continue
                difference = float(lookup["adaptive_full"] - lookup[baseline])
                differences.append(difference)
                if math.isclose(difference, 0.0, abs_tol=1e-12):
                    outcomes["ties"] += 1
                elif difference > 0:
                    outcomes["wins"] += 1
                else:
                    outcomes["losses"] += 1
            comparison_key = f"{condition}:adaptive_full_vs_{baseline}"
            comparisons[comparison_key] = outcomes
            if len(assays) < 6 or len(differences) < 6:
                wilcoxon_results[comparison_key] = {"status": "descriptive only", "n_assays": len(differences)}
            elif all(math.isclose(value, 0.0, abs_tol=1e-12) for value in differences):
                wilcoxon_results[comparison_key] = {"status": "computed", "n_assays": len(differences), "p_value": 1.0}
            else:
                result = wilcoxon(differences, alternative="two-sided", method="auto")
                wilcoxon_results[comparison_key] = {
                    "status": "computed", "n_assays": len(differences), "p_value": float(result.pvalue),
                }
    return {
        "by_assay_condition_strategy": by_assay,
        "across_assay_comparisons": comparisons,
        "wilcoxon_primary_ef": wilcoxon_results,
    }
