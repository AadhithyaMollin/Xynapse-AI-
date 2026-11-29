"""Parallel Thompson and ablation acquisition for the v2 Lab Loop."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..acquire import AcquisitionError as V1AcquisitionError, propose_strategy
from ..columns import MUTATION_KEY_COLUMNS
from ..config import load_config as load_v1_config
from ..model import GroupedBayesianLinear, ModelFitError
from ..schema import MutationKey, format_mutation
from .features_v2 import FeatureMatrices, build_position_design
from .meta import MetaPrior
from .posterior import MixturePosterior, PosteriorError, fit_posterior
from .strategies import V1_STRATEGY_REGISTRY, V2_STRATEGY_REGISTRY


class V2AcquisitionError(ValueError):
    """Raised when a v2 proposal request is malformed or infeasible."""


@dataclass(frozen=True, slots=True)
class V2BatchProposal:
    records: pd.DataFrame
    posterior: MixturePosterior
    active_position_design: np.ndarray


_OUTPUT_COLUMNS = (
    "key", "mean", "epistemic_std", "score", "reason", "rank", "component",
    "protein_id", "position", "wt", "mut",
)


def _normalized_key(raw: Any) -> tuple[str, int, str, str]:
    if isinstance(raw, MutationKey):
        if raw.protein_id is None:
            raise V2AcquisitionError("mutation keys must include protein_id")
        return raw.stable_key
    if isinstance(raw, (tuple, list)) and len(raw) == 4:
        protein, position, wt, mutant = raw
        if not isinstance(protein, str) or isinstance(position, (bool, np.bool_)) or not isinstance(position, (int, np.integer)):
            raise V2AcquisitionError(f"invalid mutation key {raw!r}")
        try:
            return MutationKey(protein, int(position), str(wt), str(mutant)).stable_key
        except ValueError as exc:
            raise V2AcquisitionError(f"invalid mutation key {raw!r}: {exc}") from exc
    raise V2AcquisitionError(f"unsupported mutation key type {type(raw).__name__}")


def derive_rng(
    *,
    assay_id: str,
    condition: str,
    strategy: str,
    seed: int,
    round_index: int,
    draw_index: int,
) -> np.random.Generator:
    """Derive an independent, order-invariant stream for one Thompson draw."""
    if not all(isinstance(value, str) and value for value in (assay_id, condition, strategy)):
        raise V2AcquisitionError("assay_id, condition, and strategy must be non-empty strings")
    for name, value in (("seed", seed), ("round_index", round_index), ("draw_index", draw_index)):
        if type(value) is not int or value < 0:
            raise V2AcquisitionError(f"{name} must be a non-negative integer")
    payload = json.dumps(
        ["loop-v2-rng-v1", assay_id, condition, strategy, seed, round_index, draw_index],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "big", signed=False))


def _validate_inputs(
    pool: pd.DataFrame,
    features: FeatureMatrices,
    prior: MetaPrior,
    labeled_keys: Iterable[object],
    labeled_values: Sequence[float],
    objective: str,
    k: int,
) -> tuple[tuple[tuple[str, int, str, str], ...], np.ndarray, np.ndarray, tuple[tuple[str, int, str, str], ...], np.ndarray]:
    if not isinstance(pool, pd.DataFrame) or pool.empty:
        raise V2AcquisitionError("candidate pool must be a non-empty DataFrame")
    missing = [column for column in MUTATION_KEY_COLUMNS if column not in pool.columns]
    if missing:
        raise V2AcquisitionError(f"candidate pool is missing mutation-key columns {missing}")
    if not isinstance(features, FeatureMatrices):
        raise V2AcquisitionError("features must be a FeatureMatrices instance")
    if not isinstance(prior, MetaPrior):
        raise V2AcquisitionError("prior must be a fitted MetaPrior")
    if objective not in {"maximize", "minimize"}:
        raise V2AcquisitionError("objective must be 'maximize' or 'minimize'")
    if type(k) is not int or k < 1:
        raise V2AcquisitionError("k must be a positive integer")

    keys = tuple(
        _normalized_key(row)
        for row in pool.loc[:, list(MUTATION_KEY_COLUMNS)].itertuples(index=False, name=None)
    )
    if len(set(keys)) != len(keys):
        raise V2AcquisitionError("candidate pool contains duplicate mutation keys")
    if tuple(features.row_keys) != keys:
        raise V2AcquisitionError("FeatureMatrices row_keys must exactly match candidate-pool row order")
    X = np.asarray(features.X, dtype=np.float64)
    if X.ndim != 2 or X.shape != (len(keys), len(features.feature_names)) or not np.isfinite(X).all():
        raise V2AcquisitionError("feature matrix must be finite and aligned to the candidate pool")
    if tuple(features.feature_names) != tuple(prior.feature_names):
        raise V2AcquisitionError("feature names/order do not match the meta-prior")
    if tuple(features.anchor_indices) != tuple(prior.anchor_indices) or tuple(features.residual_indices) != tuple(prior.residual_indices):
        raise V2AcquisitionError("feature groups do not match the meta-prior")
    positions = np.asarray(features.positions)
    if positions.ndim != 1 or positions.size != len(keys) or not np.issubdtype(positions.dtype, np.integer):
        raise V2AcquisitionError("feature positions must be an integer vector aligned to the pool")
    if np.any(positions < 1):
        raise V2AcquisitionError("feature positions must use positive one-based numbering")

    labeled = tuple(_normalized_key(key) for key in labeled_keys)
    if len(set(labeled)) != len(labeled):
        raise V2AcquisitionError("labeled keys contain duplicates")
    unknown = sorted(set(labeled) - set(keys))
    if unknown:
        raise V2AcquisitionError(f"labeled keys are outside the candidate pool: {unknown[:3]}")
    try:
        values = np.asarray(labeled_values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise V2AcquisitionError(f"labeled values must be numeric: {exc}") from exc
    if values.size != len(labeled) or not np.isfinite(values).all():
        raise V2AcquisitionError("labeled values must be finite and aligned one-to-one with labeled keys")
    return keys, X, positions.astype(np.int64), labeled, values


def _uninformative_prior(prior: MetaPrior, config: Mapping[str, Any], v1_config: Mapping[str, Any] | None) -> MetaPrior:
    source_config = dict(v1_config) if v1_config is not None else load_v1_config()
    try:
        legacy = source_config["default_prior"]
        tau_A = float(legacy["tau_A"])
        tau_R = float(legacy["tau_R"])
        sigma2 = float(legacy["sigma2"])
        tau_P = float(config["strategy_defaults"]["no_meta_tau_P"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise V2AcquisitionError(f"could not load frozen v1-style no-meta prior defaults: {exc}") from exc
    if any(not math.isfinite(value) or value <= 0.0 for value in (tau_A, tau_R, tau_P, sigma2)):
        raise V2AcquisitionError("v1-style no-meta prior defaults must be finite and positive")
    empty_hash = hashlib.sha256(b"[]").hexdigest()
    return replace(
        prior,
        theta=np.zeros_like(prior.theta),
        tau_A=tau_A,
        tau_R=tau_R,
        tau_P=tau_P,
        sigma2=sigma2,
        pi_positive=0.5,
        training_assay_ids=(),
        training_protein_ids=(),
        training_cluster_ids=(),
        orientation_responsibilities={},
        response_standardization={},
        log_likelihood_trace=(),
        jitter_records=(),
        iterations=0,
        converged=True,
        exclusion_protein_sha256=empty_hash,
        exclusion_cluster_sha256=empty_hash,
        config_hash=None,
        dataset_checksums={},
    )


def fit_strategy_posterior(
    strategy: str,
    prior: MetaPrior,
    X: np.ndarray,
    Z: np.ndarray,
    labeled_values: Sequence[float],
    *,
    min_labels_for_update: int,
    prior_tempering: float,
    config: Mapping[str, Any],
    v1_config: Mapping[str, Any] | None = None,
) -> tuple[MixturePosterior, np.ndarray]:
    """Fit the posterior used by a registered v2 strategy and its position mode."""
    if strategy not in V2_STRATEGY_REGISTRY:
        raise V2AcquisitionError(f"strategy {strategy!r} is not a v2 posterior strategy")
    x = np.asarray(X, dtype=np.float64)
    z = np.asarray(Z, dtype=np.float64)
    if x.ndim != 2 or z.ndim != 2 or x.shape[0] != z.shape[0]:
        raise V2AcquisitionError("X and Z must be aligned two-dimensional design matrices")
    active_z = np.empty((x.shape[0], 0), dtype=np.float64) if strategy == "v2_no_position" else z
    active_prior = _uninformative_prior(prior, config, v1_config) if strategy == "v2_no_meta" else prior
    try:
        posterior = fit_posterior(
            active_prior,
            x,
            active_z,
            labeled_values,
            min_labels_for_update=min_labels_for_update,
            prior_tempering=prior_tempering,
        )
    except PosteriorError as exc:
        raise V2AcquisitionError(f"could not fit v2 acquisition posterior: {exc}") from exc
    return posterior, active_z


def propose_v2_batch(
    strategy: str,
    pool: pd.DataFrame,
    features: FeatureMatrices,
    prior: MetaPrior,
    labeled_keys: Iterable[object],
    labeled_values: Sequence[float],
    objective: str,
    k: int,
    config: Mapping[str, Any],
    *,
    assay_id: str,
    condition: str,
    seed: int,
    round_index: int,
    v1_config: Mapping[str, Any] | None = None,
) -> V2BatchProposal:
    """Select a batch with independent posterior draws and stable-key ties.

    Predictive likelihood variance is excluded: uncertainty acquisition uses the
    posterior epistemic covariance only. Candidate features and prior labels are
    the sole acquisition inputs; no unqueried oracle values are accepted here.
    """
    if strategy not in V2_STRATEGY_REGISTRY:
        raise V2AcquisitionError(f"unknown v2 strategy {strategy!r}; expected {sorted(V2_STRATEGY_REGISTRY)}")
    for name, value in (("seed", seed), ("round_index", round_index)):
        if type(value) is not int or value < 0:
            raise V2AcquisitionError(f"{name} must be a non-negative integer")
    try:
        defaults = config["strategy_defaults"]
        min_labels = int(config["min_labels_for_posterior_update"])
        tempering = float(defaults["prior_tempering"])
        ell = int(defaults["ell"])
        cap_config = defaults["position_cap"]
        ts_scale = float(defaults["ts_scale"])
        beta = float(defaults["ucb_beta"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise V2AcquisitionError(f"v2 strategy defaults are incomplete: {exc}") from exc
    cap = None if cap_config == "none" else int(cap_config)
    if cap is not None and cap < 1:
        raise V2AcquisitionError("position_cap must be 'none' or a positive integer")

    keys, X, positions, labeled, values = _validate_inputs(
        pool, features, prior, labeled_keys, labeled_values, objective, k
    )
    position_design = build_position_design(positions, ell=ell)
    all_Z = position_design.matrix
    index_by_key = {key: index for index, key in enumerate(keys)}
    labeled_indices = [index_by_key[key] for key in labeled]
    posterior, _ = fit_strategy_posterior(
        strategy,
        prior,
        X[labeled_indices],
        all_Z[labeled_indices],
        values,
        min_labels_for_update=min_labels,
        prior_tempering=tempering,
        config=config,
        v1_config=v1_config,
    )
    active_Z = np.empty((len(keys), 0), dtype=np.float64) if strategy == "v2_no_position" else all_Z
    labeled_set = set(labeled)
    candidate_indices = [index for index, key in enumerate(keys) if key not in labeled_set]
    batch_size = min(k, len(candidate_indices))
    if batch_size == 0:
        return V2BatchProposal(
            records=pd.DataFrame(columns=_OUTPUT_COLUMNS),
            posterior=posterior,
            active_position_design=active_Z,
        )

    labeled_position_counts: dict[int, int] = {}
    for key in labeled:
        labeled_position_counts[key[1]] = labeled_position_counts.get(key[1], 0) + 1
    if cap is not None:
        available_per_position: dict[int, int] = {}
        for index in candidate_indices:
            position = int(positions[index])
            available_per_position[position] = available_per_position.get(position, 0) + 1
        capacity = sum(
            min(count, max(cap - labeled_position_counts.get(position, 0), 0))
            for position, count in available_per_position.items()
        )
        if capacity < batch_size:
            raise V2AcquisitionError(
                f"requested batch size {batch_size} exceeds remaining position-cap capacity {capacity}"
            )

    sign = 1.0 if objective == "maximize" else -1.0
    prediction = posterior.predict(X, active_Z)
    if strategy == "v2_no_mixture":
        component_means = prediction.component_means[0]
        component_variances = prediction.component_epistemic_variances[0]
        mean = component_means
        epistemic = component_variances
    else:
        mean = prediction.mean
        epistemic = prediction.epistemic_variance
    remaining = set(candidate_indices)
    position_counts = dict(labeled_position_counts)
    records: list[dict[str, Any]] = []

    for draw_index in range(batch_size):
        eligible = [
            index for index in remaining
            if cap is None or position_counts.get(int(positions[index]), 0) < cap
        ]
        if not eligible:
            raise V2AcquisitionError("position cap exhausted before the requested batch could be completed")
        if strategy == "v2_ucb":
            scores = sign * mean + beta * np.sqrt(np.maximum(epistemic, 0.0))
            chosen = min(eligible, key=lambda index: (-float(scores[index]), keys[index]))
            score = float(scores[chosen])
            component_index: int | None = None
            reason = "mixture_ucb"
        else:
            rng = derive_rng(
                assay_id=assay_id,
                condition=condition,
                strategy=strategy,
                seed=seed,
                round_index=round_index,
                draw_index=draw_index,
            )
            component_index = 0 if strategy == "v2_no_mixture" else int(rng.choice(2, p=posterior.weights))
            try:
                sampled_parameters = posterior.sample_parameters(component_index, rng, ts_scale=ts_scale)
            except (PosteriorError, np.linalg.LinAlgError) as exc:
                raise V2AcquisitionError(f"Thompson parameter draw failed for slot {draw_index}: {exc}") from exc
            design = np.column_stack((np.ones(len(keys), dtype=np.float64), X, active_Z))
            sampled = design @ sampled_parameters
            scores = sign * sampled
            chosen = min(eligible, key=lambda index: (-float(scores[index]), keys[index]))
            score = float(scores[chosen])
            reason = "thompson"
        key = keys[chosen]
        if strategy == "v2_ucb":
            row_mean = float(mean[chosen])
            row_std = float(math.sqrt(max(float(epistemic[chosen]), 0.0)))
        else:
            row_mean = float(mean[chosen])
            row_std = float(math.sqrt(max(float(epistemic[chosen]), 0.0)))
        records.append({
            "key": format_mutation(MutationKey(None, key[1], key[2], key[3])),
            "mean": row_mean,
            "epistemic_std": row_std,
            "score": score,
            "reason": reason,
            "rank": len(records) + 1,
            "component": component_index,
            "protein_id": key[0],
            "position": key[1],
            "wt": key[2],
            "mut": key[3],
        })
        remaining.remove(chosen)
        position_counts[key[1]] = position_counts.get(key[1], 0) + 1

    return V2BatchProposal(
        records=pd.DataFrame.from_records(records, columns=_OUTPUT_COLUMNS),
        posterior=posterior,
        active_position_design=active_Z,
    )


def propose_v1_strategy(
    strategy: str,
    pool: pd.DataFrame,
    features: FeatureMatrices,
    labeled_keys: Iterable[object],
    labeled_values: Sequence[float],
    objective: str,
    k: int,
    v1_config: Mapping[str, Any],
    seed: int,
    *,
    oracle_sign: int | None = None,
) -> pd.DataFrame:
    """Run a frozen-v1 policy on the caller-supplied Track L/F feature matrix."""
    if strategy not in V1_STRATEGY_REGISTRY:
        raise V2AcquisitionError(f"unknown v1-compatible strategy {strategy!r}")
    try:
        model = None
        if strategy in {"v1_full", "v1_greedy"} and len(labeled_values) > 0:
            index_by_key = {key: index for index, key in enumerate(features.row_keys)}
            normalized_labeled = tuple(_normalized_key(key) for key in labeled_keys)
            x = np.vstack([features.X[index_by_key[key]] for key in normalized_labeled])
            model_config = v1_config["default_prior"]
            model = GroupedBayesianLinear(
                tau_A=float(model_config["tau_A"]),
                tau_R=float(model_config["tau_R"]),
                sigma2=float(model_config["sigma2"]),
                min_labels_for_evidence_fit=int(v1_config["min_labels_for_evidence_fit"]),
                optimize_evidence=True,
            ).fit(
                x,
                np.asarray(labeled_values, dtype=np.float64),
                anchor_indices=features.anchor_indices,
                residual_indices=features.residual_indices,
            )
        legacy_name = V1_STRATEGY_REGISTRY[strategy]
        anchor_index = features.feature_names.index("esm_llr")
        result = propose_strategy(
            legacy_name,
            pool,
            labeled_keys,
            model,
            objective,
            k,
            dict(v1_config),
            seed,
            feature_matrix=features.X,
            residual_indices=features.residual_indices,
            anchor_values=features.X[:, anchor_index],
            oracle_sign=oracle_sign,
        )
    except (KeyError, TypeError, ValueError, ModelFitError, V1AcquisitionError) as exc:
        raise V2AcquisitionError(f"frozen v1 strategy {strategy!r} failed: {exc}") from exc
    return result
