"""Grouped Bayesian linear adapter with deterministic evidence optimization."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import minimize

from .schema import LoopInputError

_LOG = logging.getLogger(__name__)


class ModelFitError(LoopInputError):
    """The adapter cannot produce a numerically valid posterior."""


@dataclass(frozen=True)
class PredictiveDistribution:
    mean: np.ndarray
    epistemic_variance: np.ndarray
    total_variance: np.ndarray

    @property
    def epistemic_std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.epistemic_variance, 0.0))

    @property
    def total_std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.total_variance, 0.0))


def _stable_cholesky(matrix: np.ndarray, *, context: str) -> tuple[np.ndarray, float]:
    symmetric = (matrix + matrix.T) * 0.5
    scale = max(1.0, float(np.max(np.abs(np.diag(symmetric)))) if symmetric.size else 1.0)
    for jitter in (0.0, 1e-12 * scale, 1e-11 * scale, 1e-10 * scale, 1e-9 * scale, 1e-8 * scale, 1e-7 * scale):
        try:
            adjusted = symmetric if jitter == 0.0 else symmetric + np.eye(symmetric.shape[0]) * jitter
            factor = np.linalg.cholesky(adjusted)
            if jitter:
                _LOG.warning("Cholesky stabilization used jitter %.3g for %s", jitter, context)
            return factor, jitter
        except np.linalg.LinAlgError:
            continue
    raise ModelFitError(f"{context}: Cholesky factorization failed after bounded jitter escalation")


def rank_one_covariance_update(
    covariance: np.ndarray,
    feature_row: np.ndarray,
    noise_variance: float,
) -> np.ndarray:
    """Return the exact posterior covariance after one hypothetical observation."""
    sigma = np.asarray(covariance, dtype=np.float64)
    phi = np.asarray(feature_row, dtype=np.float64).reshape(-1)
    if sigma.ndim != 2 or sigma.shape[0] != sigma.shape[1] or sigma.shape[0] != phi.shape[0]:
        raise ModelFitError(f"covariance/feature dimensions do not agree: {sigma.shape} and {phi.shape}")
    if not np.isfinite(sigma).all() or not np.isfinite(phi).all():
        raise ModelFitError("covariance update inputs must be finite")
    if not math.isfinite(noise_variance) or noise_variance <= 0:
        raise ModelFitError(f"noise_variance must be finite and positive, got {noise_variance!r}")
    sigma_phi = sigma @ phi
    denominator = float(noise_variance + phi @ sigma_phi)
    if not math.isfinite(denominator) or denominator <= 0:
        raise ModelFitError(f"rank-one covariance denominator must be positive, got {denominator!r}")
    updated = sigma - np.outer(sigma_phi, sigma_phi) / denominator
    return (updated + updated.T) * 0.5


class GroupedBayesianLinear:
    """Bayesian linear regression with separate anchor and residual precisions.

    The intercept is unpenalized and is estimated as the observed label mean.
    Label values are centered; for a sufficiently large, non-constant labeled
    set, their centered standard deviation is used only as a numerical scaling
    factor, with posterior means and variances transformed back to assay units.
    """

    _LOG_BOUNDS = ((math.log(1e-4), math.log(1e6)),
                   (math.log(1e-4), math.log(1e6)),
                   (math.log(1e-4), math.log(1e6)))
    _RESTART_OFFSETS = (
        (0.0, 0.0, 0.0),
        (1.5, -1.5, 0.0),
        (-1.5, 1.5, 0.0),
        (0.0, 0.0, 1.5),
        (0.0, 0.0, -1.5),
    )

    def __init__(
        self,
        *,
        tau_A: float = 1e-2,
        tau_R: float = 1e1,
        sigma2: float = 1.0,
        min_labels_for_evidence_fit: int = 5,
        optimize_evidence: bool = True,
    ) -> None:
        self._validate_positive(tau_A, "tau_A")
        self._validate_positive(tau_R, "tau_R")
        self._validate_positive(sigma2, "sigma2")
        if type(min_labels_for_evidence_fit) is not int or min_labels_for_evidence_fit < 1:
            raise ModelFitError("min_labels_for_evidence_fit must be a positive integer")
        if type(optimize_evidence) is not bool:
            raise ModelFitError("optimize_evidence must be bool")
        self.default_tau_A = float(tau_A)
        self.default_tau_R = float(tau_R)
        self.default_sigma2 = float(sigma2)
        self.min_labels_for_evidence_fit = min_labels_for_evidence_fit
        self.optimize_evidence = optimize_evidence
        self.fitted_ = False

    @staticmethod
    def _validate_positive(value: float, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value <= 0:
            raise ModelFitError(f"{name} must be finite and positive, got {value!r}")

    @staticmethod
    def _validate_groups(n_features: int, anchor_indices: Iterable[int], residual_indices: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
        raw_anchors = tuple(anchor_indices)
        raw_residuals = tuple(residual_indices)
        all_indices = raw_anchors + raw_residuals
        if any(not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) for value in all_indices):
            raise ModelFitError("anchor/residual indices must be integer column positions")
        anchors = np.asarray(raw_anchors, dtype=np.int64)
        residuals = np.asarray(raw_residuals, dtype=np.int64)
        groups = np.concatenate((anchors, residuals))
        if groups.size != n_features or set(groups.tolist()) != set(range(n_features)):
            raise ModelFitError(
                f"anchor/residual indices must partition all feature columns; got {groups.tolist()} for {n_features} columns"
            )
        if np.unique(groups).size != groups.size:
            raise ModelFitError("anchor and residual feature indices must not overlap")
        return anchors, residuals

    @staticmethod
    def _posterior_for_hyperparameters(
        x: np.ndarray,
        y_centered: np.ndarray,
        anchor_indices: np.ndarray,
        residual_indices: np.ndarray,
        tau_A: float,
        tau_R: float,
        sigma2: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        n_rows, n_features = x.shape
        precision = np.empty(n_features, dtype=np.float64)
        precision[anchor_indices] = tau_A
        precision[residual_indices] = tau_R
        prior_variance = 1.0 / precision
        sqrt_prior_variance = np.sqrt(prior_variance)
        if n_rows == 0:
            weights = np.zeros(n_features, dtype=np.float64)
            covariance = np.diag(prior_variance)
            log_marginal = 0.0
            posterior_jitter = 0.0
            determinant_jitter = 0.0
        else:
            sqrt_sigma2 = math.sqrt(sigma2)
            scaled_design = (x * sqrt_prior_variance[None, :]) / sqrt_sigma2
            if n_rows <= n_features:
                # Dual-space solves avoid poorly conditioned p-by-p systems
                # when the low-N design has many collinear or unused columns.
                system = np.eye(n_rows, dtype=np.float64) + scaled_design @ scaled_design.T
                factor, posterior_jitter = _stable_cholesky(system, context="dual posterior system")
                solve_y = np.linalg.solve(factor.T, np.linalg.solve(factor, y_centered / sqrt_sigma2))
                weights = sqrt_prior_variance * (scaled_design.T @ solve_y)
                solve_design = np.linalg.solve(factor.T, np.linalg.solve(factor, scaled_design))
                covariance = np.diag(prior_variance) - (
                    sqrt_prior_variance[:, None] * (scaled_design.T @ solve_design)
                    * sqrt_prior_variance[None, :]
                )
                determinant_factor = factor
                determinant_jitter = posterior_jitter
            else:
                # Primal-space solves are cheaper once the design is tall.
                system = np.eye(n_features, dtype=np.float64) + scaled_design.T @ scaled_design
                factor, posterior_jitter = _stable_cholesky(system, context="primal posterior system")
                rhs = scaled_design.T @ (y_centered / sqrt_sigma2)
                solve_rhs = np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))
                weights = sqrt_prior_variance * solve_rhs
                identity = np.eye(n_features, dtype=np.float64)
                solve_identity = np.linalg.solve(factor.T, np.linalg.solve(factor, identity))
                covariance = (
                    sqrt_prior_variance[:, None] * solve_identity * sqrt_prior_variance[None, :]
                )
                determinant_factor = factor
                determinant_jitter = posterior_jitter
            covariance = (covariance + covariance.T) * 0.5
            logdet = n_rows * math.log(sigma2) + 2.0 * float(np.log(np.diag(determinant_factor)).sum())
            rhs_original = (x.T @ y_centered) / sigma2
            quadratic = float(y_centered @ y_centered) / sigma2 - float(rhs_original @ weights)
            log_marginal = -0.5 * (n_rows * math.log(2.0 * math.pi) + logdet + quadratic)
        if not np.isfinite(weights).all() or not np.isfinite(covariance).all() or not math.isfinite(log_marginal):
            raise ModelFitError("posterior or marginal likelihood contains a non-finite value")
        return weights, covariance, precision, log_marginal, max(posterior_jitter, determinant_jitter)

    def _optimize_hyperparameters(
        self,
        x: np.ndarray,
        y_centered: np.ndarray,
        anchor_indices: np.ndarray,
        residual_indices: np.ndarray,
    ) -> tuple[float, float, float, float, float, list[dict[str, object]]]:
        defaults = (self.default_tau_A, self.default_tau_R, self.default_sigma2)
        _, _, _, default_lml, _ = self._posterior_for_hyperparameters(
            x, y_centered, anchor_indices, residual_indices, *defaults
        )
        candidates: list[tuple[float, tuple[float, float, float]]] = [(default_lml, defaults)]
        restart_status: list[dict[str, object]] = []
        base_logs = np.log(np.asarray(defaults, dtype=np.float64))

        def objective(log_parameters: np.ndarray) -> float:
            parameters = np.exp(log_parameters)
            likelihood = self._posterior_for_hyperparameters(
                x, y_centered, anchor_indices, residual_indices,
                float(parameters[0]), float(parameters[1]), float(parameters[2]),
            )[3]
            return -likelihood

        for restart_index, offset in enumerate(self._RESTART_OFFSETS):
            initial = np.clip(base_logs + np.asarray(offset),
                              [bound[0] for bound in self._LOG_BOUNDS],
                              [bound[1] for bound in self._LOG_BOUNDS])
            result = minimize(
                objective,
                initial,
                method="L-BFGS-B",
                bounds=self._LOG_BOUNDS,
                options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8, "maxls": 30},
            )
            restart_status.append({
                "restart": restart_index,
                "success": bool(result.success),
                "message": str(result.message),
                "objective": float(result.fun),
            })
            if result.success and np.isfinite(result.fun):
                parameters = (
                    float(np.exp(result.x[0])),
                    float(np.exp(result.x[1])),
                    float(np.exp(result.x[2])),
                )
                candidates.append((-float(result.fun), parameters))
        successful_restarts = [entry for entry in restart_status if entry["success"]]
        if not successful_restarts:
            raise ModelFitError(f"all marginal-likelihood restarts failed: {restart_status}")
        best_lml, best_parameters = max(candidates, key=lambda item: item[0])
        return (*best_parameters, float(best_lml), float(default_lml), restart_status)

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        anchor_indices: Iterable[int],
        residual_indices: Iterable[int],
    ) -> "GroupedBayesianLinear":
        try:
            features = np.asarray(x, dtype=np.float64)
            labels = np.asarray(y, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelFitError(f"X and y must be numeric arrays: {exc}") from exc
        if features.ndim != 2:
            raise ModelFitError(f"X must be a two-dimensional matrix, got shape {features.shape}")
        if features.shape[0] != labels.size:
            raise ModelFitError(f"X rows ({features.shape[0]}) and y values ({labels.size}) must match")
        if not np.isfinite(features).all():
            row, column = np.argwhere(~np.isfinite(features))[0]
            raise ModelFitError(f"X contains a non-finite value at row {row}, column {column}")
        if not np.isfinite(labels).all():
            row = int(np.flatnonzero(~np.isfinite(labels))[0])
            raise ModelFitError(f"y contains a non-finite assay value at row {row}")
        anchors, residuals = self._validate_groups(features.shape[1], anchor_indices, residual_indices)
        if features.shape[1] == 0:
            raise ModelFitError("X must contain at least one feature")

        n_labels = labels.size
        intercept = float(labels.mean()) if n_labels else 0.0
        centered = labels - intercept if n_labels else labels.copy()
        label_scale = 1.0
        if n_labels >= self.min_labels_for_evidence_fit and centered.size and float(np.std(centered)) > np.finfo(float).eps:
            label_scale = float(np.std(centered, ddof=0))
        normalized_centered = centered / label_scale

        if (
            self.optimize_evidence
            and n_labels >= self.min_labels_for_evidence_fit
            and float(np.std(centered)) > np.finfo(float).eps
        ):
            tau_A, tau_R, sigma2_model, best_lml, default_lml, restart_status = self._optimize_hyperparameters(
                features, normalized_centered, anchors, residuals
            )
            weights_model, covariance_model, precision, _, posterior_jitter = self._posterior_for_hyperparameters(
                features, normalized_centered, anchors, residuals, tau_A, tau_R, sigma2_model
            )
            self.default_log_marginal_likelihood_ = default_lml
            self.log_marginal_likelihood_ = best_lml
        else:
            tau_A, tau_R, sigma2_model = self.default_tau_A, self.default_tau_R, self.default_sigma2
            weights_model, covariance_model, precision, lml, posterior_jitter = self._posterior_for_hyperparameters(
                features, normalized_centered, anchors, residuals, tau_A, tau_R, sigma2_model
            )
            self.default_log_marginal_likelihood_ = lml
            self.log_marginal_likelihood_ = lml
            restart_status = []

        self.n_labels_ = int(n_labels)
        self.n_features_in_ = int(features.shape[1])
        self.anchor_indices_ = tuple(int(value) for value in anchors)
        self.residual_indices_ = tuple(int(value) for value in residuals)
        self.intercept_ = intercept
        self.label_scale_ = label_scale
        self.tau_A_ = float(tau_A)
        self.tau_R_ = float(tau_R)
        self.sigma2_model_ = float(sigma2_model)
        self.sigma2_ = float(sigma2_model * label_scale * label_scale)
        self.weights_ = weights_model * label_scale
        self.posterior_covariance_ = covariance_model * label_scale * label_scale
        self.precision_ = precision
        self.optimizer_restarts_ = restart_status
        self.jitter_used_ = float(posterior_jitter)
        self.fitted_ = True
        return self

    def predict(self, x: np.ndarray) -> PredictiveDistribution:
        if not self.fitted_:
            raise ModelFitError("GroupedBayesianLinear must be fitted before predict")
        try:
            features = np.asarray(x, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ModelFitError(f"prediction X must be a numeric array: {exc}") from exc
        if features.ndim != 2 or features.shape[1] != self.n_features_in_:
            raise ModelFitError(
                f"prediction X must have shape (n, {self.n_features_in_}), got {features.shape}"
            )
        if not np.isfinite(features).all():
            row, column = np.argwhere(~np.isfinite(features))[0]
            raise ModelFitError(f"prediction X contains a non-finite value at row {row}, column {column}")
        mean = self.intercept_ + features @ self.weights_
        epistemic = np.einsum("ij,jk,ik->i", features, self.posterior_covariance_, features, optimize=True)
        epistemic = np.maximum(epistemic, 0.0)
        total = epistemic + self.sigma2_
        return PredictiveDistribution(mean=mean, epistemic_variance=epistemic, total_variance=total)

    def update_covariance(self, feature_row: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise ModelFitError("GroupedBayesianLinear must be fitted before covariance updates")
        return rank_one_covariance_update(self.posterior_covariance_, feature_row, self.sigma2_)
