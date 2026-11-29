"""Exact EM for the v2 hierarchical cross-assay Gaussian prior."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
import math
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata


_LOGGER = logging.getLogger(__name__)
_INTERCEPT_PRECISION = 1e-6
_MIN_VARIANCE = 1e-8
_MAX_VARIANCE = 1e8


class MetaFitError(ValueError):
    """Raised when meta-training inputs or numerical updates are invalid."""


@dataclass(frozen=True, slots=True)
class AssayData:
    assay_id: str
    protein_id: str
    cluster_id: str
    X: np.ndarray
    Z: np.ndarray
    y: np.ndarray
    feature_names: tuple[str, ...]
    anchor_indices: tuple[int, ...]
    residual_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _ComponentState:
    mean: np.ndarray
    covariance: np.ndarray
    log_evidence: float


@dataclass(frozen=True, slots=True)
class _AssayState:
    assay: AssayData
    X: np.ndarray
    Z: np.ndarray
    y: np.ndarray
    design: np.ndarray
    xtx: np.ndarray
    dty: np.ndarray
    yty: float
    response_mean: float
    response_scale: float
    components: tuple[_ComponentState, _ComponentState]
    responsibilities: tuple[float, float]


@dataclass(frozen=True, slots=True)
class MetaPrior:
    theta: np.ndarray
    tau_A: float
    tau_R: float
    tau_P: float
    sigma2: float
    pi_positive: float
    feature_names: tuple[str, ...]
    anchor_indices: tuple[int, ...]
    residual_indices: tuple[int, ...]
    anchor_index: int
    training_assay_ids: tuple[str, ...]
    training_protein_ids: tuple[str, ...]
    training_cluster_ids: tuple[str, ...]
    orientation_responsibilities: Mapping[str, float]
    response_standardization: Mapping[str, Mapping[str, float | int]]
    log_likelihood_trace: tuple[float, ...]
    jitter_records: tuple[Mapping[str, float | str | int], ...]
    iterations: int
    converged: bool
    exclusion_protein_sha256: str
    exclusion_cluster_sha256: str
    config_hash: str | None
    dataset_checksums: Mapping[str, str]

    def to_dict(self) -> dict[str, object]:
        """Return the compact, JSON-serializable fitted-prior payload."""
        return {
            "schema_version": 1,
            "theta": self.theta.tolist(),
            "tau_A": self.tau_A,
            "tau_R": self.tau_R,
            "tau_P": self.tau_P,
            "sigma2": self.sigma2,
            "pi_positive": self.pi_positive,
            "feature_names": list(self.feature_names),
            "anchor_indices": list(self.anchor_indices),
            "residual_indices": list(self.residual_indices),
            "anchor_index": self.anchor_index,
            "response_standardization_rule": "per-assay full-label mean and population standard deviation; unit scale for constant responses",
            "training_assay_ids": list(self.training_assay_ids),
            "training_protein_ids": list(self.training_protein_ids),
            "training_cluster_ids": list(self.training_cluster_ids),
            "orientation_responsibilities": dict(sorted(self.orientation_responsibilities.items())),
            "response_standardization": {
                assay_id: dict(self.response_standardization[assay_id])
                for assay_id in sorted(self.response_standardization)
            },
            "log_likelihood_trace": list(self.log_likelihood_trace),
            "jitter_records": [dict(record) for record in self.jitter_records],
            "iterations": self.iterations,
            "converged": self.converged,
            "exclusion_set_hashes": {
                "proteins_sha256": self.exclusion_protein_sha256,
                "clusters_sha256": self.exclusion_cluster_sha256,
            },
            "config_hash": self.config_hash,
            "dataset_checksums": dict(sorted(self.dataset_checksums.items())),
        }


def _stable_json_hash(values: Iterable[str]) -> str:
    encoded = json.dumps(sorted(set(values)), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_precision(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MetaFitError(f"{name} must be a finite positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise MetaFitError(f"{name} must be a finite positive number")
    return result


def _validate_assays(
    assays: Sequence[AssayData],
    exclude_proteins: set[str],
    exclude_clusters: set[str],
) -> tuple[list[_AssayState], tuple[str, ...], tuple[int, ...], tuple[int, ...], int]:
    if not isinstance(assays, Sequence) or not assays:
        raise MetaFitError("assays must be a non-empty sequence")
    ids: set[str] = set()
    feature_names: tuple[str, ...] | None = None
    anchor_indices: tuple[int, ...] | None = None
    residual_indices: tuple[int, ...] | None = None
    anchor_index: int | None = None
    states: list[_AssayState] = []
    for item in assays:
        if not isinstance(item, AssayData):
            raise MetaFitError(f"each meta-training item must be AssayData, got {type(item).__name__}")
        for field_name in ("assay_id", "protein_id", "cluster_id"):
            value = getattr(item, field_name)
            if not isinstance(value, str) or not value.strip():
                raise MetaFitError(f"{field_name} must be a non-empty string")
        if item.assay_id in ids:
            raise MetaFitError(f"duplicate meta-training assay id {item.assay_id!r}")
        ids.add(item.assay_id)
        if item.protein_id in exclude_proteins:
            raise MetaFitError(f"assay {item.assay_id!r} protein {item.protein_id!r} is in exclude_proteins")
        if item.cluster_id in exclude_clusters:
            raise MetaFitError(f"assay {item.assay_id!r} cluster {item.cluster_id!r} is in exclude_clusters")
        try:
            X = np.asarray(item.X, dtype=np.float64)
            Z = np.asarray(item.Z, dtype=np.float64)
            y = np.asarray(item.y, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError, OverflowError) as exc:
            raise MetaFitError(f"assay {item.assay_id!r}: X, Z and y must be numeric: {exc}") from exc
        if X.ndim != 2 or Z.ndim != 2:
            raise MetaFitError(f"assay {item.assay_id!r}: X and Z must be two-dimensional")
        if X.shape[0] != y.size or Z.shape[0] != y.size:
            raise MetaFitError(
                f"assay {item.assay_id!r}: X, Z and y row counts differ ({X.shape[0]}, {Z.shape[0]}, {y.size})"
            )
        if not np.isfinite(X).all() or not np.isfinite(Z).all() or not np.isfinite(y).all():
            raise MetaFitError(f"assay {item.assay_id!r}: X, Z or y contains NaN/inf")
        names = tuple(item.feature_names)
        if len(names) != X.shape[1] or len(set(names)) != len(names):
            raise MetaFitError(f"assay {item.assay_id!r}: feature_names must uniquely name every X column")
        anchors = tuple(item.anchor_indices)
        residuals = tuple(item.residual_indices)
        all_indices = anchors + residuals
        if (
            not anchors
            or not residuals
            or len(all_indices) != X.shape[1]
            or set(all_indices) != set(range(X.shape[1]))
            or len(set(all_indices)) != len(all_indices)
            or any(type(index) is not int for index in all_indices)
        ):
            raise MetaFitError(f"assay {item.assay_id!r}: anchor/residual indices must partition all X columns")
        if "esm_llr" not in names:
            raise MetaFitError(f"assay {item.assay_id!r}: canonical anchor feature 'esm_llr' is required")
        current_anchor_index = names.index("esm_llr")
        if current_anchor_index not in anchors:
            raise MetaFitError(f"assay {item.assay_id!r}: esm_llr must belong to the anchor feature group")
        if feature_names is None:
            feature_names, anchor_indices, residual_indices, anchor_index = names, anchors, residuals, current_anchor_index
        elif (names, anchors, residuals, current_anchor_index) != (
            feature_names, anchor_indices, residual_indices, anchor_index
        ):
            raise MetaFitError("all assays must share identical feature names, order, and group assignments")

        n_rows = y.size
        response_mean = float(y.mean()) if n_rows else 0.0
        centered = y - response_mean if n_rows else y.copy()
        response_scale = float(np.std(centered, ddof=0)) if n_rows else 1.0
        if not math.isfinite(response_scale) or response_scale <= np.finfo(np.float64).eps:
            response_scale = 1.0
        standardized_y = centered / response_scale
        design = np.column_stack((np.ones(n_rows, dtype=np.float64), X, Z))
        states.append(
            _AssayState(
                assay=item,
                X=X,
                Z=Z,
                y=standardized_y,
                design=design,
                xtx=design.T @ design,
                dty=design.T @ standardized_y,
                yty=float(standardized_y @ standardized_y),
                response_mean=response_mean,
                response_scale=response_scale,
                components=(),
                responsibilities=(0.5, 0.5),
            )
        )
    states.sort(key=lambda state: (state.assay.assay_id, state.assay.protein_id, state.assay.cluster_id))
    assert feature_names is not None and anchor_indices is not None and residual_indices is not None and anchor_index is not None
    return states, feature_names, anchor_indices, residual_indices, anchor_index


def _prior_precision(p: int, q: int, anchor_indices: tuple[int, ...], residual_indices: tuple[int, ...], tau_A: float, tau_R: float, tau_P: float) -> np.ndarray:
    precision = np.empty(1 + p + q, dtype=np.float64)
    precision[0] = _INTERCEPT_PRECISION
    precision[1 : 1 + p] = 0.0
    precision[1 + np.asarray(anchor_indices, dtype=np.int64)] = tau_A
    precision[1 + np.asarray(residual_indices, dtype=np.int64)] = tau_R
    precision[1 + p :] = tau_P
    if not np.isfinite(precision).all() or np.any(precision <= 0.0):
        raise MetaFitError("constructed prior precision contains non-positive or non-finite values")
    return precision


def _cholesky(matrix: np.ndarray, assay_id: str, iteration: int, jitter_records: list[dict[str, float | str | int]]) -> tuple[np.ndarray, float]:
    identity = np.eye(matrix.shape[0], dtype=np.float64)
    jitter = 0.0
    for _ in range(9):
        try:
            factor = np.linalg.cholesky(matrix + jitter * identity)
            if jitter > 0.0:
                record: dict[str, float | str | int] = {
                    "assay_id": assay_id,
                    "iteration": iteration,
                    "jitter": jitter,
                }
                jitter_records.append(record)
                _LOGGER.warning("meta posterior Cholesky used jitter=%g for assay=%s iteration=%d", jitter, assay_id, iteration)
            return factor, jitter
        except np.linalg.LinAlgError:
            jitter = 1e-12 if jitter == 0.0 else jitter * 10.0
    raise MetaFitError(f"assay {assay_id!r}: posterior precision is not positive definite after jitter escalation")


def _solve_cholesky(factor: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    return np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))


def _component_pair(
    state: _AssayState,
    theta: np.ndarray,
    precision: np.ndarray,
    sigma2: float,
    n_features: int,
    iteration: int,
    jitter_records: list[dict[str, float | str | int]],
) -> tuple[_ComponentState, _ComponentState, float]:
    n_rows = state.y.size
    p = state.X.shape[1]
    q = state.Z.shape[1]
    system = np.diag(precision) + state.xtx / sigma2
    factor, jitter = _cholesky(system, state.assay.assay_id, iteration, jitter_records)
    covariance = _solve_cholesky(factor, np.eye(system.shape[0], dtype=np.float64))
    covariance = (covariance + covariance.T) * 0.5
    logdet_system = 2.0 * float(np.log(np.diag(factor)).sum())
    logdet_prior_precision = float(np.log(precision).sum())
    base_quadratic = state.yty / sigma2
    shared = 0.5 * (logdet_prior_precision - logdet_system) - 0.5 * (
        n_rows * math.log(2.0 * math.pi) + n_rows * math.log(sigma2) + base_quadratic
    )
    components: list[_ComponentState] = []
    for sign in (1.0, -1.0):
        prior_mean = np.zeros(1 + p + q, dtype=np.float64)
        prior_mean[1 : 1 + p] = sign * theta
        rhs = precision * prior_mean + state.dty / sigma2
        mean = _solve_cholesky(factor, rhs)
        prior_quadratic = float(prior_mean @ (precision * prior_mean))
        log_evidence = shared - 0.5 * (prior_quadratic - float(rhs @ mean))
        if not np.isfinite(mean).all() or not np.isfinite(covariance).all() or not math.isfinite(log_evidence):
            raise MetaFitError(f"assay {state.assay.assay_id!r}: posterior or log evidence is non-finite")
        components.append(_ComponentState(mean=mean, covariance=covariance, log_evidence=log_evidence))
    return components[0], components[1], jitter


def _logsumexp(values: np.ndarray) -> float:
    maximum = float(np.max(values))
    if not math.isfinite(maximum):
        return maximum
    return maximum + math.log(float(np.exp(values - maximum).sum()))


def _expectation(
    states: list[_AssayState],
    theta: np.ndarray,
    tau_A: float,
    tau_R: float,
    tau_P: float,
    sigma2: float,
    pi_positive: float,
    anchor_indices: tuple[int, ...],
    residual_indices: tuple[int, ...],
    iteration: int,
    jitter_records: list[dict[str, float | str | int]],
) -> tuple[list[_AssayState], float]:
    updated: list[_AssayState] = []
    total = 0.0
    for state in states:
        precision = _prior_precision(
            state.X.shape[1], state.Z.shape[1], anchor_indices, residual_indices, tau_A, tau_R, tau_P
        )
        positive, negative, _ = _component_pair(
            state, theta, precision, sigma2, state.X.shape[1], iteration, jitter_records
        )
        log_weights = np.asarray(
            [math.log(pi_positive) + positive.log_evidence, math.log1p(-pi_positive) + negative.log_evidence],
            dtype=np.float64,
        )
        log_normalizer = _logsumexp(log_weights)
        responsibilities = np.exp(log_weights - log_normalizer)
        total += log_normalizer
        updated.append(
            _AssayState(
                assay=state.assay,
                X=state.X,
                Z=state.Z,
                y=state.y,
                design=state.design,
                xtx=state.xtx,
                dty=state.dty,
                yty=state.yty,
                response_mean=state.response_mean,
                response_scale=state.response_scale,
                components=(positive, negative),
                responsibilities=(float(responsibilities[0]), float(responsibilities[1])),
            )
        )
    if not math.isfinite(total):
        raise MetaFitError("meta log likelihood is non-finite")
    return updated, total


def _variance(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise MetaFitError(f"M-step produced non-finite {name}")
    return float(np.clip(value, _MIN_VARIANCE, _MAX_VARIANCE))


def _maximization(
    states: list[_AssayState],
    old_theta: np.ndarray,
    anchor_indices: tuple[int, ...],
    residual_indices: tuple[int, ...],
) -> tuple[np.ndarray, float, float, float, float, float]:
    n_assays = len(states)
    p = old_theta.size
    theta_numerator = np.zeros(p, dtype=np.float64)
    position_variance = 0.0
    position_dof = 0
    noise_sum = 0.0
    noise_n = 0
    positive_mass = 0.0
    for state in states:
        q = state.Z.shape[1]
        p_start = 1
        z_start = 1 + p
        for sign_index, sign in enumerate((1.0, -1.0)):
            responsibility = state.responsibilities[sign_index]
            component = state.components[sign_index]
            mean = component.mean
            covariance = component.covariance
            weights_mean = mean[p_start : p_start + p]
            theta_numerator += responsibility * sign * weights_mean
            z_mean = mean[z_start : z_start + q]
            if q:
                position_variance += responsibility * (
                    float(z_mean @ z_mean) + float(np.trace(covariance[z_start : z_start + q, z_start : z_start + q]))
                )
                position_dof += q if sign_index == 0 else 0
            residual_y = state.y - state.design @ mean
            noise_sum += responsibility * (
                float(residual_y @ residual_y) + float(np.trace(covariance @ state.xtx))
            )
            noise_n += state.y.size if sign_index == 0 else 0
            if sign_index == 0:
                positive_mass += responsibility
    theta = theta_numerator / n_assays
    delta_A = 0.0
    delta_R = 0.0
    for state in states:
        for sign_index, sign in enumerate((1.0, -1.0)):
            responsibility = state.responsibilities[sign_index]
            component = state.components[sign_index]
            weights_mean = component.mean[1 : 1 + p]
            covariance = component.covariance
            if anchor_indices:
                group = np.asarray(anchor_indices, dtype=np.int64)
                residual = weights_mean[group] - sign * theta[group]
                delta_A += responsibility * (
                    float(residual @ residual)
                    + float(np.trace(covariance[np.ix_(1 + group, 1 + group)]))
                )
            if residual_indices:
                group = np.asarray(residual_indices, dtype=np.int64)
                residual = weights_mean[group] - sign * theta[group]
                delta_R += responsibility * (
                    float(residual @ residual)
                    + float(np.trace(covariance[np.ix_(1 + group, 1 + group)]))
                )
    variance_A = _variance(delta_A / (n_assays * len(anchor_indices)), "anchor deviation variance")
    variance_R = _variance(delta_R / (n_assays * len(residual_indices)), "residual deviation variance")
    variance_P = _variance(position_variance / max(position_dof, 1), "position variance")
    sigma2 = _variance(noise_sum / max(noise_n, 1), "noise variance")
    pi_positive = float(np.clip(positive_mass / n_assays, 0.02, 0.98))
    return theta, 1.0 / variance_A, 1.0 / variance_R, 1.0 / variance_P, sigma2, pi_positive


def _spearman_sign(anchor: np.ndarray, y: np.ndarray) -> float:
    """Return the deterministic sign of Spearman(anchor, y), defaulting to +1 if undefined."""
    ranked_anchor = rankdata(anchor, method="average")
    ranked_y = rankdata(y, method="average")
    if ranked_anchor.size < 2 or np.std(ranked_anchor) <= np.finfo(np.float64).eps:
        return 1.0
    if np.std(ranked_y) <= np.finfo(np.float64).eps:
        return 1.0
    rho = float(np.corrcoef(ranked_anchor, ranked_y)[0, 1])
    return -1.0 if math.isfinite(rho) and rho < 0.0 else 1.0


def _initialize_theta(states: list[_AssayState], anchor_index: int) -> np.ndarray:
    p = states[0].X.shape[1]
    xtx = np.eye(p, dtype=np.float64)
    xty = np.zeros(p, dtype=np.float64)
    for state in states:
        anchor = state.X[:, anchor_index]
        sign = _spearman_sign(anchor, state.y)
        centered_X = state.X - state.X.mean(axis=0, keepdims=True) if state.y.size else state.X
        centered_y = state.y - state.y.mean() if state.y.size else state.y
        xtx += centered_X.T @ centered_X
        xty += centered_X.T @ (sign * centered_y)
    theta = np.linalg.solve(xtx, xty)
    if theta[anchor_index] < 0.0:
        theta = -theta
    return theta


def fit_meta(
    assays: Sequence[AssayData],
    *,
    exclude_proteins: Iterable[str] = (),
    exclude_clusters: Iterable[str] = (),
    em_max_iter: int = 200,
    em_tol: float = 1e-6,
    config_hash: str | None = None,
    dataset_checksums: Mapping[str, str] | None = None,
) -> MetaPrior:
    """Fit the shared orientation-mixture prior, asserting R15 exclusions.

    Assay response values are standardized from the full assay. Included assay
    protein and cluster IDs are checked against both exclusion sets before any
    numerical work begins. Input assay order does not affect fitted results.
    """
    if type(em_max_iter) is not int or em_max_iter < 1:
        raise MetaFitError("em_max_iter must be a positive integer")
    if isinstance(em_tol, bool) or not isinstance(em_tol, (int, float)) or not math.isfinite(float(em_tol)) or em_tol <= 0:
        raise MetaFitError("em_tol must be finite and strictly positive")
    proteins = {str(value) for value in exclude_proteins}
    clusters = {str(value) for value in exclude_clusters}
    states, feature_names, anchor_indices, residual_indices, anchor_index = _validate_assays(
        assays, proteins, clusters
    )
    if config_hash is not None and (not isinstance(config_hash, str) or len(config_hash) != 64):
        raise MetaFitError("config_hash must be a SHA-256 hex digest or None")
    if config_hash is not None:
        try:
            int(config_hash, 16)
        except ValueError as exc:
            raise MetaFitError("config_hash must be a SHA-256 hex digest or None") from exc
    checksums = dict(dataset_checksums or {})
    for name, digest in checksums.items():
        if not isinstance(name, str) or not name or not isinstance(digest, str) or len(digest) != 64:
            raise MetaFitError("dataset_checksums must map non-empty names to SHA-256 hex digests")
        try:
            int(digest, 16)
        except ValueError as exc:
            raise MetaFitError(f"dataset checksum for {name!r} is not hexadecimal") from exc

    p = states[0].X.shape[1]
    theta = _initialize_theta(states, anchor_index)
    tau_A = 1.0
    tau_R = 1.0
    tau_P = 1.0
    sigma2 = 1.0
    pi_positive = 0.5
    trace: list[float] = []
    jitter_records: list[dict[str, float | str | int]] = []
    converged = False
    current_states, current_ll = _expectation(
        states, theta, tau_A, tau_R, tau_P, sigma2, pi_positive,
        anchor_indices, residual_indices, 0, jitter_records,
    )
    trace.append(current_ll)
    for iteration in range(1, em_max_iter + 1):
        updated = _maximization(current_states, theta, anchor_indices, residual_indices)
        theta_new, tau_A_new, tau_R_new, tau_P_new, sigma2_new, pi_new = updated
        if theta_new[anchor_index] < 0.0:
            theta_new = -theta_new
            pi_new = 1.0 - pi_new
        next_states, next_ll = _expectation(
            states, theta_new, tau_A_new, tau_R_new, tau_P_new, sigma2_new, pi_new,
            anchor_indices, residual_indices, iteration, jitter_records,
        )
        allowed_drop = 1e-8 * max(1.0, abs(current_ll))
        if next_ll < current_ll - allowed_drop:
            raise MetaFitError(
                f"EM log likelihood decreased at iteration {iteration}: {current_ll:.12g} -> {next_ll:.12g}"
            )
        trace.append(next_ll)
        delta = next_ll - current_ll
        theta, tau_A, tau_R, tau_P, sigma2, pi_positive = (
            theta_new, tau_A_new, tau_R_new, tau_P_new, sigma2_new, pi_new
        )
        current_states, current_ll = next_states, next_ll
        if delta <= float(em_tol) * max(1.0, abs(current_ll)):
            converged = True
            break

    if not math.isfinite(theta[anchor_index]) or theta[anchor_index] < 0.0:
        raise MetaFitError("canonical anchor orientation is not identifiable with a non-negative theta coefficient")
    responses = {state.assay.assay_id: state.responsibilities[0] for state in current_states}
    response_stats = {
        state.assay.assay_id: {
            "n_labels": int(state.y.size),
            "mean": state.response_mean,
            "sd": state.response_scale,
        }
        for state in current_states
    }
    return MetaPrior(
        theta=theta.copy(),
        tau_A=tau_A,
        tau_R=tau_R,
        tau_P=tau_P,
        sigma2=sigma2,
        pi_positive=pi_positive,
        feature_names=feature_names,
        anchor_indices=anchor_indices,
        residual_indices=residual_indices,
        anchor_index=anchor_index,
        training_assay_ids=tuple(state.assay.assay_id for state in current_states),
        training_protein_ids=tuple(sorted({state.assay.protein_id for state in current_states})),
        training_cluster_ids=tuple(sorted({state.assay.cluster_id for state in current_states})),
        orientation_responsibilities=responses,
        response_standardization=response_stats,
        log_likelihood_trace=tuple(trace),
        jitter_records=tuple(jitter_records),
        iterations=len(trace) - 1,
        converged=converged,
        exclusion_protein_sha256=_stable_json_hash(proteins),
        exclusion_cluster_sha256=_stable_json_hash(clusters),
        config_hash=config_hash,
        dataset_checksums=checksums,
    )
