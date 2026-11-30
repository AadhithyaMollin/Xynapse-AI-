"""Sealed, causal v2 episode simulation and evaluation metrics."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..columns import MUTATION_KEY_COLUMNS
from ..config import load_config as load_v1_config
from ..metrics import (
    best_found_percentile,
    discovery_curve_auc,
    enrichment_factor_vectorized,
    top_q_keys,
)
from ..oracle import OracleError, SealedOracle
from ..schema import LoopInputError, MutationKey
from .acquire import (
    V2AcquisitionError,
    derive_rng,
    propose_v1_strategy,
    propose_v2_batch,
)
from .calibrate import (
    V2CalibrationError,
    loo_variance_inflation,
    mixture_prediction_interval,
    orientation_estimate,
)
from .features_v2 import FeatureMatrices, V2FeatureError, build_feature_matrices, build_position_design
from .meta import MetaPrior
from .posterior import PosteriorError, fit_posterior
from .strategies import STRATEGY_REGISTRY, V1_STRATEGY_REGISTRY, V2_STRATEGY_REGISTRY


class V2SimulationError(LoopInputError):
    """Raised when a v2 episode violates sealing, provenance, or metric contracts."""


@dataclass(frozen=True, slots=True)
class V2Assay:
    assay_id: str
    target: str
    protein_id: str
    cluster_id: str
    objective: str
    candidate_pool: pd.DataFrame
    track: str = "L"
    data_origin: str = "REAL"
    dataset_ids: tuple[str, ...] = ()
    dataset_checksums: Mapping[str, str] | None = None
    numbering_transform: str = "identity"


def _key(raw: Any) -> tuple[str, int, str, str]:
    if isinstance(raw, MutationKey):
        if raw.protein_id is None:
            raise V2SimulationError("mutation keys must include protein_id")
        return raw.stable_key
    if isinstance(raw, (tuple, list)) and len(raw) == 4:
        protein, position, wt, mutant = raw
        if not isinstance(protein, str) or isinstance(position, (bool, np.bool_)) or not isinstance(position, (int, np.integer)):
            raise V2SimulationError(f"invalid mutation key {raw!r}")
        try:
            return MutationKey(protein, int(position), str(wt), str(mutant)).stable_key
        except ValueError as exc:
            raise V2SimulationError(f"invalid mutation key {raw!r}: {exc}") from exc
    raise V2SimulationError(f"unsupported mutation key type {type(raw).__name__}")


def _sha256_payload(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_evaluation_labels(labels: Mapping[Any, float], *, condition: str) -> dict[tuple[str, int, str, str], float]:
    if not isinstance(labels, Mapping) or not labels:
        raise V2SimulationError("evaluation_labels must be a non-empty mutation-key mapping")
    normalized: dict[tuple[str, int, str, str], float] = {}
    for raw_key, raw_value in labels.items():
        key = _key(raw_key)
        if key in normalized:
            raise V2SimulationError(f"evaluation labels contain duplicate normalized key {key}")
        try:
            value = float(raw_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise V2SimulationError(f"evaluation label for {key} must be numeric: {exc}") from exc
        if not math.isfinite(value):
            raise V2SimulationError(f"evaluation label for {key} must be finite")
        normalized[key] = -value if condition == "sign_flipped" else value
    return normalized


def _true_orientation(anchor: np.ndarray, values: np.ndarray) -> int:
    if anchor.size < 2 or values.size != anchor.size or np.ptp(anchor) == 0.0 or np.ptp(values) == 0.0:
        return 1
    rho = float(spearmanr(anchor, values).statistic)
    return -1 if math.isfinite(rho) and rho < 0.0 else 1


def _assert_meta_exclusion(assay: V2Assay, prior: MetaPrior) -> None:
    if assay.protein_id in prior.training_protein_ids:
        raise V2SimulationError(
            f"R15 violation: evaluated protein {assay.protein_id!r} occurs in the meta-training prior"
        )
    if assay.cluster_id in prior.training_cluster_ids:
        raise V2SimulationError(
            f"R15 violation: evaluated cluster {assay.cluster_id!r} occurs in the meta-training prior"
        )


def _v2_diagnostic_posterior(
    strategy: str,
    prior: MetaPrior,
    X: np.ndarray,
    Z: np.ndarray,
    labeled_indices: Sequence[int],
    values: Sequence[float],
    config: Mapping[str, Any],
    v1_config: Mapping[str, Any],
) -> tuple[Any, np.ndarray, MetaPrior]:
    selected_strategy = strategy if strategy in V2_STRATEGY_REGISTRY else "v2_full"
    defaults = config["strategy_defaults"]
    active_z = np.empty((X.shape[0], 0), dtype=np.float64) if selected_strategy == "v2_no_position" else Z
    active_prior = prior
    if selected_strategy == "v2_no_meta":
        from .acquire import _uninformative_prior
        active_prior = _uninformative_prior(prior, config, v1_config)
    rows = np.asarray(labeled_indices, dtype=np.int64)
    posterior = fit_posterior(
        active_prior,
        X[rows],
        active_z[rows],
        values,
        min_labels_for_update=int(config["min_labels_for_posterior_update"]),
        prior_tempering=float(defaults["prior_tempering"]),
    )
    return posterior, active_z, active_prior


def simulate_v2_episode(
    assay: V2Assay,
    strategy: str,
    prior: MetaPrior,
    config: Mapping[str, Any],
    *,
    seed: int,
    condition: str = "as_is",
    evaluation_labels: Mapping[Any, float],
    oracle: Any | None = None,
    v1_config: Mapping[str, Any] | None = None,
    reliability_sink: list[tuple[float, int]] | None = None,
) -> dict[str, Any]:
    """Run an episode without making unqueried labels visible to acquisition.

    The evaluator holds ``evaluation_labels`` separately. Acquisition receives a
    feature-only pool and only values explicitly returned by ``oracle.query``.
    Orientation ``+1`` always means assay values increase with canonical ``esm_llr``.
    """
    if not isinstance(assay, V2Assay):
        raise V2SimulationError("assay must be a V2Assay record")
    if strategy not in STRATEGY_REGISTRY:
        raise V2SimulationError(f"unknown strategy {strategy!r}; expected {list(STRATEGY_REGISTRY)}")
    if type(seed) is not int or seed < 0:
        raise V2SimulationError("seed must be a non-negative integer")
    if condition not in {"as_is", "sign_flipped"}:
        raise V2SimulationError("condition must be 'as_is' or 'sign_flipped'")
    if assay.objective not in {"maximize", "minimize"}:
        raise V2SimulationError("assay objective must be 'maximize' or 'minimize'")
    if assay.data_origin not in {"REAL", "TEST_FIXTURE"}:
        raise V2SimulationError("data_origin must be REAL; TEST_FIXTURE is permitted only for tests")
    _assert_meta_exclusion(assay, prior)
    if not assay.assay_id or not assay.protein_id or not assay.cluster_id:
        raise V2SimulationError("assay, protein, and cluster IDs must be non-empty")
    if assay.data_origin == "REAL" and (not assay.dataset_ids or not assay.dataset_checksums):
        raise V2SimulationError("REAL v2 assays require dataset_ids and dataset_checksums")
    if not isinstance(assay.numbering_transform, str) or not assay.numbering_transform.strip():
        raise V2SimulationError("numbering_transform must be a non-empty string")

    truth = _normalize_evaluation_labels(evaluation_labels, condition=condition)
    if oracle is None:
        sealed = SealedOracle(truth)
    else:
        sealed = oracle
    try:
        oracle_keys = tuple(sorted({_key(key) for key in sealed.pool_keys}))
    except (AttributeError, OracleError, TypeError, ValueError) as exc:
        raise V2SimulationError(f"oracle must expose only pool_keys and query(keys): {exc}") from exc

    pool = assay.candidate_pool
    if not isinstance(pool, pd.DataFrame) or pool.empty:
        raise V2SimulationError("candidate_pool must be a non-empty DataFrame")
    missing = [column for column in MUTATION_KEY_COLUMNS if column not in pool.columns]
    if missing:
        raise V2SimulationError(f"candidate_pool is missing mutation-key columns {missing}")
    raw_keys = tuple(
        _key(row)
        for row in pool.loc[:, list(MUTATION_KEY_COLUMNS)].itertuples(index=False, name=None)
    )
    if len(set(raw_keys)) != len(raw_keys):
        raise V2SimulationError("candidate_pool contains duplicate mutation keys")
    if any(key[0] != assay.protein_id for key in raw_keys):
        raise V2SimulationError("candidate_pool contains rows for a protein other than the assay protein")
    pool_index = {key: index for index, key in enumerate(raw_keys)}
    intersection_keys = tuple(sorted(set(raw_keys).intersection(oracle_keys)))
    if not intersection_keys:
        raise V2SimulationError("scored/oracle pool intersection is empty")
    absent_truth = sorted(set(intersection_keys) - set(truth))
    if absent_truth:
        raise V2SimulationError(f"evaluation labels are missing intersected keys: {absent_truth[:3]}")
    selected_pool = pool.iloc[[pool_index[key] for key in intersection_keys]].reset_index(drop=True)
    try:
        features = build_feature_matrices(selected_pool, track=assay.track)
    except V2FeatureError as exc:
        raise V2SimulationError(f"could not build pool-standardized v2 features: {exc}") from exc
    keys = features.row_keys
    if keys != intersection_keys:
        raise V2SimulationError("feature construction changed the stable pool-key order")
    index_by_key = {key: index for index, key in enumerate(keys)}
    X = features.X
    position_design = build_position_design(features.positions, ell=int(config["strategy_defaults"]["ell"]))
    Z = position_design.matrix
    values = np.asarray([truth[key] for key in keys], dtype=np.float64)
    objective = assay.objective if condition == "as_is" else (
        "minimize" if assay.objective == "maximize" else "maximize"
    )
    top_keys = top_q_keys(keys, values, float(config["top_q"]), objective)
    anchor_index = features.feature_names.index("esm_llr")
    true_sign = _true_orientation(X[:, anchor_index], values)
    full_v1_config = dict(v1_config) if v1_config is not None else load_v1_config()

    history_keys: list[tuple[str, int, str, str]] = []
    history_values: list[float] = []
    round_records: list[dict[str, Any]] = []
    queried: list[tuple[str, int, str, str]] = []
    query_values: list[float] = []
    top_set = set(top_keys)
    batch_size = int(config["batch_size"])
    rounds = int(config["rounds"])
    min_labels = int(config["min_labels_for_posterior_update"])
    resolve_p = float(config["direction_resolve_p"])
    loo_min = int(config["loo_min_labels"])
    inflation_values = config["inflation_clip"]
    if not isinstance(inflation_values, (list, tuple)) or len(inflation_values) != 2:
        raise V2SimulationError("inflation_clip must contain exactly two numeric bounds")
    inflation_clip = (float(inflation_values[0]), float(inflation_values[1]))
    nominal = float(config["interval_nominal"])
    diagnostic_prior = prior

    for round_index in range(rounds):
        if strategy in V2_STRATEGY_REGISTRY:
            proposal = propose_v2_batch(
                strategy,
                selected_pool,
                features,
                prior,
                history_keys,
                history_values,
                objective,
                batch_size,
                config,
                assay_id=assay.assay_id,
                condition=condition,
                seed=seed,
                round_index=round_index,
                v1_config=full_v1_config,
            )
            proposed = proposal.records
        else:
            rng = derive_rng(
                assay_id=assay.assay_id,
                condition=condition,
                strategy=strategy,
                seed=seed,
                round_index=round_index,
                draw_index=0,
            )
            legacy_seed = int(rng.integers(0, 2**32, dtype=np.uint32))
            proposed = propose_v1_strategy(
                strategy,
                selected_pool,
                features,
                history_keys,
                history_values,
                objective,
                batch_size,
                full_v1_config,
                legacy_seed,
                oracle_sign=true_sign,
            )
        if proposed.empty:
            break
        batch_keys = tuple(
            (str(row.protein_id), int(row.position), str(row.wt), str(row.mut))
            for row in proposed.itertuples(index=False)
        )
        expected_batch = min(batch_size, len(keys) - len(history_keys))
        if len(batch_keys) != expected_batch:
            raise V2SimulationError(
                f"strategy {strategy!r} returned batch size {len(batch_keys)}; expected {expected_batch}"
            )
        if len(set(batch_keys)) != len(batch_keys):
            raise V2SimulationError("strategy returned duplicate mutation keys")
        if set(batch_keys).intersection(history_keys):
            raise V2SimulationError("strategy proposed an already-labeled mutation")
        if not set(batch_keys).issubset(set(keys)):
            raise V2SimulationError("strategy proposed mutation keys outside the scored/oracle pool")
        try:
            queried_values = sealed.query(batch_keys)
        except (AttributeError, OracleError, KeyError, ValueError) as exc:
            raise V2SimulationError(f"oracle query failed for proposed batch: {exc}") from exc
        if len(queried_values) != len(batch_keys):
            raise V2SimulationError("oracle returned a different number of values than queried keys")
        for key, value in zip(batch_keys, queried_values, strict=True):
            try:
                numeric = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise V2SimulationError(f"oracle returned a non-numeric value for {key}: {exc}") from exc
            if not math.isfinite(numeric):
                raise V2SimulationError(f"oracle returned a non-finite value for {key}")
            history_keys.append(key)
            history_values.append(numeric)
            queried.append(key)
            query_values.append(numeric)

        calibration_strategy = strategy if strategy in V2_STRATEGY_REGISTRY else "v2_full"
        history_indices = [index_by_key[key] for key in history_keys]
        try:
            diagnostic_posterior, active_Z, diagnostic_prior = _v2_diagnostic_posterior(
                calibration_strategy, prior, X, Z,
                history_indices, history_values, config, full_v1_config,
            )
            direction = orientation_estimate(
                diagnostic_posterior.p_positive,
                len(history_keys),
                resolve_probability=resolve_p,
                min_labels=min_labels,
            )
            kappa, loo = loo_variance_inflation(
                diagnostic_prior,
                X[history_indices],
                active_Z[history_indices],
                history_values,
                min_labels=loo_min,
                inflation_clip=inflation_clip,
                prior_tempering=float(config["strategy_defaults"]["prior_tempering"]),
            )
        except (PosteriorError, V2CalibrationError, V2AcquisitionError, ValueError) as exc:
            raise V2SimulationError(f"posterior diagnostics failed after round {round_index + 1}: {exc}") from exc

        queried_set = set(history_keys)
        unqueried_indices = [index for index, key in enumerate(keys) if key not in queried_set]
        interval_coverage: float | None = None
        if unqueried_indices:
            unqueried_Z = active_Z[unqueried_indices]
            lower, upper = mixture_prediction_interval(
                diagnostic_posterior,
                X[unqueried_indices],
                unqueried_Z,
                nominal=nominal,
                variance_inflation=kappa,
            )
            unqueried_truth = np.asarray([truth[keys[index]] for index in unqueried_indices], dtype=np.float64)
            interval_coverage = float(np.mean((unqueried_truth >= lower) & (unqueried_truth <= upper)))

        if reliability_sink is not None:
            reliability_sink.append((direction.probability_positive, true_sign))
        hits = sum(key in top_set for key in queried)
        best_percentile = best_found_percentile(values, query_values, objective)
        round_records.append({
            "round": round_index + 1,
            "batch_keys": [list(key) for key in batch_keys],
            "cumulative_queries": len(queried),
            "hits_in_top_q": int(hits),
            "best_value_percentile": best_percentile,
            "orientation_probability_positive": direction.probability_positive,
            "orientation_state": direction.state,
            "orientation_convention": direction.convention,
            "true_orientation_sign": true_sign,
            "loo_variance_inflation": kappa,
            "loo_n": int(len(loo.standardized_residuals)) if loo is not None else 0,
            "interval_coverage_unqueried": interval_coverage,
            "unqueried_count": len(unqueried_indices),
        })
    if not queried:
        raise V2SimulationError(f"strategy {strategy!r} made no queries")
    ef = enrichment_factor_vectorized(queried, top_keys, float(config["top_q"]))
    auc = discovery_curve_auc(
        [record["hits_in_top_q"] for record in round_records],
        [record["cumulative_queries"] for record in round_records],
        total_budget=round_records[-1]["cumulative_queries"],
    ) if len(round_records) > 1 else 0.0
    if not assay.dataset_ids or not assay.dataset_checksums:
        if assay.data_origin == "REAL":
            raise V2SimulationError("REAL episode result lost its dataset provenance")
        dataset_ids = [f"TEST_FIXTURE:{assay.assay_id}"]
        dataset_checksums = {"test_fixture": _sha256_payload([list(key) for key in keys])}
    else:
        dataset_ids = sorted(set(assay.dataset_ids))
        dataset_checksums = dict(sorted(assay.dataset_checksums.items()))
    if assay.data_origin == "REAL":
        if not dataset_ids or not dataset_checksums:
            raise V2SimulationError("REAL episode result requires dataset IDs and checksums")
        for name, digest in dataset_checksums.items():
            if not isinstance(name, str) or not name or not isinstance(digest, str) or len(digest) != 64:
                raise V2SimulationError("REAL dataset checksums must map non-empty names to SHA-256 digests")
            try:
                int(digest, 16)
            except ValueError as exc:
                raise V2SimulationError(f"REAL dataset checksum for {name!r} is not hexadecimal") from exc
    return {
        "schema_version": 1,
        "data_origin": assay.data_origin,
        "dataset_ids": dataset_ids,
        "dataset_checksums": dataset_checksums,
        "source_artifact_checksums": {
            "meta_prior_sha256": _sha256_payload(prior.to_dict()),
            "diagnostic_prior_sha256": _sha256_payload(diagnostic_prior.to_dict()),
            "config_sha256": _sha256_payload(dict(config)),
        },
        "meta_training_assay_ids": list(diagnostic_prior.training_assay_ids),
        "meta_training_protein_ids": list(diagnostic_prior.training_protein_ids),
        "meta_training_cluster_ids": list(diagnostic_prior.training_cluster_ids),
        "runtime_checked_meta_training_assay_ids": list(prior.training_assay_ids),
        "runtime_checked_meta_training_protein_ids": list(prior.training_protein_ids),
        "runtime_checked_meta_training_cluster_ids": list(prior.training_cluster_ids),
        "exclusion_set_hashes": {
            "proteins_sha256": prior.exclusion_protein_sha256,
            "clusters_sha256": prior.exclusion_cluster_sha256,
        },
        "diagnostic_prior_exclusion_set_hashes": {
            "proteins_sha256": diagnostic_prior.exclusion_protein_sha256,
            "clusters_sha256": diagnostic_prior.exclusion_cluster_sha256,
        },
        "acquisition_meta_training_assay_ids": list(prior.training_assay_ids) if strategy in V2_STRATEGY_REGISTRY and strategy != "v2_no_meta" else [],
        "numbering_transform": assay.numbering_transform,
        "assay_id": assay.assay_id,
        "target": assay.target,
        "protein_id": assay.protein_id,
        "cluster_id": assay.cluster_id,
        "condition": condition,
        "objective": objective,
        "strategy": strategy,
        "seed": seed,
        "true_orientation_sign": true_sign,
        "orientation_convention": "positive means assay values increase with canonical esm_llr",
        "pool": {
            "n_scored": len(raw_keys),
            "n_oracle_labeled": len(oracle_keys),
            "n_intersection": len(keys),
            "n_scored_without_label": len(set(raw_keys) - set(oracle_keys)),
            "n_labeled_without_score": len(set(oracle_keys) - set(raw_keys)),
            "top_q_count": len(top_keys),
        },
        "rounds": round_records,
        "metrics": {
            "EF@B": ef,
            "hits_in_top_q": round_records[-1]["hits_in_top_q"],
            "n_queried": len(queried),
            "q": float(config["top_q"]),
            "discovery_curve_auc": auc,
            "best_found_percentile": round_records[-1]["best_value_percentile"],
            "orientation_probability_positive_final": round_records[-1]["orientation_probability_positive"],
            "orientation_state_final": round_records[-1]["orientation_state"],
            "interval_coverage_final": round_records[-1]["interval_coverage_unqueried"],
        },
    }
