"""Conjugate Gaussian posterior and latent-orientation mixture."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .meta import MetaPrior, _INTERCEPT_PRECISION


class PosteriorError(ValueError):
    """Raised when posterior inputs or Gaussian solves are invalid."""


@dataclass(frozen=True, slots=True)
class GaussianPosterior:
    mean: np.ndarray
    covariance: np.ndarray
    log_evidence: float
    jitter: float


@dataclass(frozen=True, slots=True)
class MixturePrediction:
    mean: np.ndarray
    epistemic_variance: np.ndarray
    total_variance: np.ndarray
    component_means: tuple[np.ndarray, np.ndarray]
    component_epistemic_variances: tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True, slots=True)
class MixturePosterior:
    components: tuple[GaussianPosterior, GaussianPosterior]
    weights: np.ndarray
    prior_weights: np.ndarray
    n_labels: int
    response_mean: float
    response_scale: float
    updated: bool
    sigma2: float
    feature_count: int
    position_count: int
    feature_names: tuple[str, ...]
    anchor_indices: tuple[int, ...]
    residual_indices: tuple[int, ...]
    prior_tempering: float

    @property
    def p_positive(self) -> float:
        return float(self.weights[0])

    def predict(self, X: np.ndarray, Z: np.ndarray) -> MixturePrediction:
        x, z = _validate_design(X, Z, self.feature_count, self.position_count)
        design = np.column_stack((np.ones(x.shape[0], dtype=np.float64), x, z))
        component_means: list[np.ndarray] = []
        component_variances: list[np.ndarray] = []
        for component in self.components:
            mean = design @ component.mean
            epistemic = np.einsum("ij,jk,ik->i", design, component.covariance, design, optimize=True)
            component_means.append(mean)
            component_variances.append(np.maximum(epistemic, 0.0))
        mixture_mean = self.weights[0] * component_means[0] + self.weights[1] * component_means[1]
        epistemic = np.zeros(x.shape[0], dtype=np.float64)
        for index in range(2):
            difference = component_means[index] - mixture_mean
            epistemic += self.weights[index] * (component_variances[index] + difference * difference)
        epistemic = np.maximum(epistemic, 0.0)
        total = epistemic + self.sigma2
        return MixturePrediction(
            mean=mixture_mean,
            epistemic_variance=epistemic,
            total_variance=total,
            component_means=(component_means[0], component_means[1]),
            component_epistemic_variances=(component_variances[0], component_variances[1]),
        )

    def predict_in_response_units(self, X: np.ndarray, Z: np.ndarray) -> MixturePrediction:
        """Transform standardized predictions and variances back to label units."""
        prediction = self.predict(X, Z)
        variance_scale = self.response_scale * self.response_scale
        return MixturePrediction(
            mean=self.response_mean + self.response_scale * prediction.mean,
            epistemic_variance=variance_scale * prediction.epistemic_variance,
            total_variance=variance_scale * prediction.total_variance,
            component_means=tuple(
                self.response_mean + self.response_scale * mean for mean in prediction.component_means
            ),
            component_epistemic_variances=tuple(
                variance_scale * variance for variance in prediction.component_epistemic_variances
            ),
        )

    def sample_parameters(
        self,
        component_index: int,
        rng: np.random.Generator,
        *,
        ts_scale: float = 1.0,
    ) -> np.ndarray:
        if type(component_index) is not int or component_index not in (0, 1):
            raise PosteriorError("component_index must be 0 (positive) or 1 (negative)")
        if not isinstance(rng, np.random.Generator):
            raise PosteriorError("rng must be a numpy Generator")
        if isinstance(ts_scale, bool) or not isinstance(ts_scale, (int, float)):
            raise PosteriorError("ts_scale must be finite and positive")
        scale = float(ts_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise PosteriorError("ts_scale must be finite and positive")
        component = self.components[component_index]
        covariance = component.covariance * scale
        factor = np.linalg.cholesky((covariance + covariance.T) * 0.5)
        return component.mean + factor @ rng.standard_normal(component.mean.size)


def _validate_design(X: np.ndarray, Z: np.ndarray, p: int, q: int) -> tuple[np.ndarray, np.ndarray]:
    try:
        x = np.asarray(X, dtype=np.float64)
        z = np.asarray(Z, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PosteriorError(f"X and Z must be numeric matrices: {exc}") from exc
    if x.ndim != 2 or x.shape[1] != p:
        raise PosteriorError(f"X must have shape (n, {p}), got {x.shape}")
    if z.ndim != 2 or z.shape != (x.shape[0], q):
        raise PosteriorError(f"Z must have shape ({x.shape[0]}, {q}), got {z.shape}")
    for name, matrix in (("X", x), ("Z", z)):
        if not np.isfinite(matrix).all():
            row, column = np.argwhere(~np.isfinite(matrix))[0]
            raise PosteriorError(f"{name} contains a non-finite value at row {row}, column {column}")
    return x, z


def gaussian_linear_posterior(
    design: np.ndarray,
    y: np.ndarray,
    *,
    prior_mean: np.ndarray,
    prior_precision: np.ndarray,
    sigma2: float,
) -> GaussianPosterior:
    """Closed-form BLR posterior using a precision-space Cholesky solve."""
    try:
        D = np.asarray(design, dtype=np.float64)
        labels = np.asarray(y, dtype=np.float64).reshape(-1)
        mean0 = np.asarray(prior_mean, dtype=np.float64).reshape(-1)
        precision = np.asarray(prior_precision, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PosteriorError(f"design, y and prior arrays must be numeric: {exc}") from exc
    if isinstance(sigma2, bool) or not isinstance(sigma2, (int, float)):
        raise PosteriorError("sigma2 must be finite and positive")
    variance = float(sigma2)
    if D.ndim != 2 or D.shape[0] != labels.size or D.shape[1] != mean0.size or mean0.size != precision.size:
        raise PosteriorError("design, y, prior_mean and prior_precision shapes are inconsistent")
    if not np.isfinite(D).all() or not np.isfinite(labels).all() or not np.isfinite(mean0).all():
        raise PosteriorError("design, y and prior_mean must contain only finite values")
    if not np.isfinite(precision).all() or np.any(precision <= 0.0):
        raise PosteriorError("prior_precision entries must be finite and positive")
    if not math.isfinite(variance) or variance <= 0.0:
        raise PosteriorError("sigma2 must be finite and positive")
    n, d = D.shape
    if n == 0:
        return GaussianPosterior(
            mean=mean0.copy(),
            covariance=np.diag(1.0 / precision),
            log_evidence=0.0,
            jitter=0.0,
        )

    system = np.diag(precision) + (D.T @ D) / variance
    identity = np.eye(d, dtype=np.float64)
    jitter = 0.0
    factor: np.ndarray | None = None
    for _ in range(9):
        try:
            factor = np.linalg.cholesky(system + jitter * identity)
            break
        except np.linalg.LinAlgError:
            jitter = 1e-12 if jitter == 0.0 else jitter * 10.0
    if factor is None:
        raise PosteriorError("posterior precision is not positive definite after jitter escalation")

    solve = lambda rhs: np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))
    rhs = precision * mean0 + (D.T @ labels) / variance
    posterior_mean = solve(rhs)
    posterior_covariance = solve(identity)
    posterior_covariance = (posterior_covariance + posterior_covariance.T) * 0.5
    logdet_system = 2.0 * float(np.log(np.diag(factor)).sum())
    logdet_prior_precision = float(np.log(precision).sum())
    quadratic = (
        float(labels @ labels) / variance
        + float(mean0 @ (precision * mean0))
        - float(rhs @ posterior_mean)
    )
    log_evidence = -0.5 * (
        n * math.log(2.0 * math.pi)
        + n * math.log(variance)
        + logdet_system
        - logdet_prior_precision
        + quadratic
    )
    if not np.isfinite(posterior_mean).all() or not np.isfinite(posterior_covariance).all() or not math.isfinite(log_evidence):
        raise PosteriorError("posterior solve produced non-finite output")
    return GaussianPosterior(posterior_mean, posterior_covariance, float(log_evidence), jitter)


def _group_precision(prior: MetaPrior, q: int, prior_tempering: float) -> np.ndarray:
    p = len(prior.feature_names)
    precision = np.empty(1 + p + q, dtype=np.float64)
    precision[0] = _INTERCEPT_PRECISION
    precision[1 : 1 + p] = 0.0
    precision[1 + np.asarray(prior.anchor_indices, dtype=np.int64)] = prior.tau_A * prior_tempering
    precision[1 + np.asarray(prior.residual_indices, dtype=np.int64)] = prior.tau_R * prior_tempering
    precision[1 + p :] = prior.tau_P * prior_tempering
    if np.any(precision <= 0.0) or not np.isfinite(precision).all():
        raise PosteriorError("tempered prior precisions must remain finite and positive")
    return precision


def _response_standardization(y: np.ndarray) -> tuple[np.ndarray, float, float]:
    center = float(np.mean(y))
    median = float(np.median(y))
    mad_scale = 1.4826 * float(np.median(np.abs(y - median)))
    scale = max(mad_scale, 1e-8)
    return (y - center) / scale, center, scale


def fit_posterior(
    prior: MetaPrior,
    X: np.ndarray,
    Z: np.ndarray,
    y: np.ndarray,
    *,
    min_labels_for_update: int = 4,
    prior_tempering: float = 1.0,
) -> MixturePosterior:
    """Fit the orientation mixture, retaining prior weights below the threshold."""
    if not isinstance(prior, MetaPrior):
        raise PosteriorError("prior must be a fitted MetaPrior")
    theta = np.asarray(prior.theta, dtype=np.float64)
    if theta.shape != (len(prior.feature_names),) or not np.isfinite(theta).all():
        raise PosteriorError("prior theta must be finite and match feature_names")
    if not 0.0 < prior.pi_positive < 1.0:
        raise PosteriorError("prior pi_positive must be strictly between 0 and 1")
    if any(not math.isfinite(value) or value <= 0.0 for value in (prior.tau_A, prior.tau_R, prior.tau_P, prior.sigma2)):
        raise PosteriorError("prior precisions and sigma2 must be finite and positive")
    if type(min_labels_for_update) is not int or min_labels_for_update < 1:
        raise PosteriorError("min_labels_for_update must be a positive integer")
    if isinstance(prior_tempering, bool) or not isinstance(prior_tempering, (int, float)):
        raise PosteriorError("prior_tempering must be finite and in (0, 1]")
    tempering = float(prior_tempering)
    if not math.isfinite(tempering) or not 0.0 < tempering <= 1.0:
        raise PosteriorError("prior_tempering must be finite and in (0, 1]")
    try:
        raw_z = np.asarray(Z, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PosteriorError(f"Z must be a numeric matrix: {exc}") from exc
    if raw_z.ndim != 2:
        raise PosteriorError(f"Z must be two-dimensional, got shape {raw_z.shape}")
    x, z = _validate_design(X, raw_z, len(prior.feature_names), raw_z.shape[1])
    try:
        labels = np.asarray(y, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PosteriorError(f"y must be a numeric vector: {exc}") from exc
    if labels.size != x.shape[0]:
        raise PosteriorError(f"X/Z rows ({x.shape[0]}) and y labels ({labels.size}) must match")
    if not np.isfinite(labels).all():
        row = int(np.flatnonzero(~np.isfinite(labels))[0])
        raise PosteriorError(f"y contains a non-finite value at row {row}")

    n, p = x.shape
    q = z.shape[1]
    precision = _group_precision(prior, q, tempering)
    prior_weights = np.asarray([prior.pi_positive, 1.0 - prior.pi_positive], dtype=np.float64)
    prior_weights /= prior_weights.sum()
    components: list[GaussianPosterior] = []
    response_mean = 0.0
    response_scale = 1.0
    updated = n >= min_labels_for_update
    if updated:
        standardized_y, response_mean, response_scale = _response_standardization(labels)
        design = np.column_stack((np.ones(n, dtype=np.float64), x, z))
        for sign in (1.0, -1.0):
            mean0 = np.zeros(1 + p + q, dtype=np.float64)
            mean0[1 : 1 + p] = sign * prior.theta
            components.append(
                gaussian_linear_posterior(
                    design,
                    standardized_y,
                    prior_mean=mean0,
                    prior_precision=precision,
                    sigma2=prior.sigma2,
                )
            )
        log_weights = np.asarray(
            [
                math.log(prior_weights[0]) + components[0].log_evidence,
                math.log(prior_weights[1]) + components[1].log_evidence,
            ],
            dtype=np.float64,
        )
        maximum = float(np.max(log_weights))
        normalized = np.exp(log_weights - maximum)
        weights = normalized / normalized.sum()
    else:
        for sign in (1.0, -1.0):
            mean0 = np.zeros(1 + p + q, dtype=np.float64)
            mean0[1 : 1 + p] = sign * prior.theta
            components.append(
                GaussianPosterior(
                    mean=mean0,
                    covariance=np.diag(1.0 / precision),
                    log_evidence=0.0,
                    jitter=0.0,
                )
            )
        weights = prior_weights.copy()
    return MixturePosterior(
        components=(components[0], components[1]),
        weights=weights,
        prior_weights=prior_weights,
        n_labels=n,
        response_mean=response_mean,
        response_scale=response_scale,
        updated=updated,
        sigma2=prior.sigma2,
        feature_count=p,
        position_count=q,
        feature_names=prior.feature_names,
        anchor_indices=prior.anchor_indices,
        residual_indices=prior.residual_indices,
        prior_tempering=tempering,
    )
