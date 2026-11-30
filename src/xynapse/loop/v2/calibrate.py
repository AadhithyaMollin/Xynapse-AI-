"""Orientation reporting, LOO variance inflation, and mixture intervals."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
from scipy.special import ndtr

from .meta import MetaPrior
from .posterior import MixturePosterior, PosteriorError, fit_posterior


class V2CalibrationError(ValueError):
    """Raised when orientation or predictive calibration inputs are invalid."""


@dataclass(frozen=True, slots=True)
class OrientationEstimate:
    probability_positive: float
    state: str
    n_labels: int
    convention: str = "positive means assay values increase with canonical esm_llr"


@dataclass(frozen=True, slots=True)
class LOOResult:
    standardized_residuals: np.ndarray
    leverage: np.ndarray
    map_component: int


def orientation_estimate(
    probability_positive: float,
    n_labels: int,
    *,
    resolve_probability: float = 0.95,
    min_labels: int = 4,
) -> OrientationEstimate:
    if isinstance(probability_positive, bool) or not isinstance(probability_positive, (int, float)):
        raise V2CalibrationError("probability_positive must be finite and in [0, 1]")
    probability = float(probability_positive)
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise V2CalibrationError("probability_positive must be finite and in [0, 1]")
    if type(n_labels) is not int or n_labels < 0:
        raise V2CalibrationError("n_labels must be a non-negative integer")
    if type(min_labels) is not int or min_labels < 1:
        raise V2CalibrationError("min_labels must be a positive integer")
    if isinstance(resolve_probability, bool) or not isinstance(resolve_probability, (int, float)):
        raise V2CalibrationError("resolve_probability must be finite and in (0.5, 1)")
    threshold = float(resolve_probability)
    if not math.isfinite(threshold) or not 0.5 < threshold < 1.0:
        raise V2CalibrationError("resolve_probability must be finite and in (0.5, 1)")
    if n_labels < min_labels:
        state = "insufficient_data"
    elif probability >= threshold:
        state = "resolved_positive"
    elif probability <= 1.0 - threshold:
        state = "resolved_negative"
    else:
        state = "ambiguous"
    return OrientationEstimate(probability, state, n_labels)


def loo_standardized_residuals(
    prior: MetaPrior,
    X: Any,
    Z: Any,
    y: Any,
    *,
    prior_tempering: float = 1.0,
) -> LOOResult:
    """Compute conditional LOO residuals for the MAP orientation component.

    With ``e = y - D m`` and ``h_ii = D_i S D_i.T / sigma2``, the exact
    Gaussian leave-one-out predictive variance is ``sigma2 / (1-h_ii)``.
    Labels use the same full-observation MAD scaling as the fitted posterior.
    """
    try:
        x = np.asarray(X, dtype=np.float64)
        z = np.asarray(Z, dtype=np.float64)
        labels = np.asarray(y, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise V2CalibrationError(f"X, Z, and y must be numeric: {exc}") from exc
    if x.ndim != 2 or z.ndim != 2 or x.shape[0] != z.shape[0] or labels.size != x.shape[0]:
        raise V2CalibrationError("X, Z, and y must have equal row counts and two-dimensional designs")
    if labels.size < 2:
        raise V2CalibrationError("LOO residuals require at least two labels")
    if not np.isfinite(x).all() or not np.isfinite(z).all() or not np.isfinite(labels).all():
        raise V2CalibrationError("LOO inputs must contain only finite values")
    try:
        posterior = fit_posterior(
            prior, x, z, labels,
            min_labels_for_update=1,
            prior_tempering=prior_tempering,
        )
    except PosteriorError as exc:
        raise V2CalibrationError(f"could not fit posterior for LOO residuals: {exc}") from exc
    if not posterior.updated:
        raise V2CalibrationError("LOO posterior did not update despite the two-label minimum")

    component_index = int(np.argmax(posterior.weights))
    component = posterior.components[component_index]
    design = np.column_stack((np.ones(labels.size, dtype=np.float64), x, z))
    standardized_y = (labels - posterior.response_mean) / posterior.response_scale
    sigma2 = posterior.sigma2
    leverage = np.einsum(
        "ij,jk,ik->i", design, component.covariance, design, optimize=True
    ) / sigma2
    remaining_fraction = 1.0 - leverage
    if not np.isfinite(leverage).all() or np.any(remaining_fraction <= 0.0):
        row = int(np.flatnonzero((remaining_fraction <= 0.0) | ~np.isfinite(remaining_fraction))[0])
        raise V2CalibrationError(f"LOO leverage is numerically singular at row {row}")
    residual = standardized_y - design @ component.mean
    standardized = residual / np.sqrt(sigma2 * remaining_fraction)
    if not np.isfinite(standardized).all():
        raise V2CalibrationError("LOO standardized residuals contain non-finite values")
    return LOOResult(standardized, leverage, component_index)


def loo_variance_inflation(
    prior: MetaPrior,
    X: Any,
    Z: Any,
    y: Any,
    *,
    min_labels: int = 8,
    inflation_clip: tuple[float, float] = (0.5, 4.0),
    prior_tempering: float = 1.0,
) -> tuple[float, LOOResult | None]:
    if type(min_labels) is not int or min_labels < 1:
        raise V2CalibrationError("min_labels must be a positive integer")
    if not isinstance(inflation_clip, (tuple, list)) or len(inflation_clip) != 2:
        raise V2CalibrationError("inflation_clip must contain lower and upper bounds")
    try:
        lower, upper = (float(inflation_clip[0]), float(inflation_clip[1]))
    except (TypeError, ValueError, OverflowError) as exc:
        raise V2CalibrationError(f"inflation_clip bounds must be numeric: {exc}") from exc
    if not math.isfinite(lower) or not math.isfinite(upper) or lower <= 0.0 or lower >= upper:
        raise V2CalibrationError("inflation_clip must contain increasing positive finite bounds")
    try:
        labels = np.asarray(y, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise V2CalibrationError(f"y must be numeric: {exc}") from exc
    if not np.isfinite(labels).all():
        raise V2CalibrationError("y must contain only finite values")
    if labels.size < min_labels:
        return 1.0, None
    result = loo_standardized_residuals(
        prior, X, Z, labels, prior_tempering=prior_tempering
    )
    inflation = float(np.clip(np.mean(result.standardized_residuals**2), lower, upper))
    if not math.isfinite(inflation):
        raise V2CalibrationError("LOO variance inflation is non-finite")
    return inflation, result


def mixture_prediction_interval(
    posterior: MixturePosterior,
    X: Any,
    Z: Any,
    *,
    nominal: float = 0.80,
    variance_inflation: float = 1.0,
    max_iterations: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(posterior, MixturePosterior):
        raise V2CalibrationError("posterior must be a MixturePosterior")
    if isinstance(nominal, bool) or not isinstance(nominal, (int, float)):
        raise V2CalibrationError("nominal must be finite and in (0, 1)")
    probability = float(nominal)
    if not math.isfinite(probability) or not 0.0 < probability < 1.0:
        raise V2CalibrationError("nominal must be finite and in (0, 1)")
    if isinstance(variance_inflation, bool) or not isinstance(variance_inflation, (int, float)):
        raise V2CalibrationError("variance_inflation must be finite and positive")
    inflation = float(variance_inflation)
    if not math.isfinite(inflation) or inflation <= 0.0:
        raise V2CalibrationError("variance_inflation must be finite and positive")
    if type(max_iterations) is not int or max_iterations < 1:
        raise V2CalibrationError("max_iterations must be a positive integer")
    try:
        prediction = posterior.predict(np.asarray(X, dtype=np.float64), np.asarray(Z, dtype=np.float64))
    except (PosteriorError, TypeError, ValueError, OverflowError) as exc:
        raise V2CalibrationError(f"could not form mixture prediction: {exc}") from exc
    component_means = np.vstack(prediction.component_means)
    component_variances = np.vstack(prediction.component_epistemic_variances) + posterior.sigma2
    scale = posterior.response_scale
    means = posterior.response_mean + scale * component_means
    variances = np.maximum(component_variances, 0.0) * (scale * scale) * inflation
    standard_deviations = np.sqrt(variances)
    if not np.isfinite(means).all() or not np.isfinite(standard_deviations).all() or np.any(standard_deviations <= 0.0):
        raise V2CalibrationError("mixture interval component moments must be finite with positive variance")

    tail = (1.0 - probability) / 2.0
    quantiles = (tail, 1.0 - tail)
    lower_bounds: list[np.ndarray] = []
    upper_bounds: list[np.ndarray] = []
    weights = posterior.weights.reshape(2, 1)
    for quantile in quantiles:
        low = np.min(means - 10.0 * standard_deviations, axis=0)
        high = np.max(means + 10.0 * standard_deviations, axis=0)
        for _ in range(max_iterations):
            midpoint = (low + high) * 0.5
            cdf = np.sum(
                weights * ndtr((midpoint[None, :] - means) / standard_deviations),
                axis=0,
            )
            move_low = cdf < quantile
            low = np.where(move_low, midpoint, low)
            high = np.where(move_low, high, midpoint)
        bound = (low + high) * 0.5
        if quantile < 0.5:
            lower_bounds.append(bound)
        else:
            upper_bounds.append(bound)
    if len(lower_bounds) != 1 or len(upper_bounds) != 1:
        raise V2CalibrationError("mixture interval inversion failed to produce both central bounds")
    return lower_bounds[0], upper_bounds[0]


def reliability_summary(
    observations: Sequence[tuple[float, int]],
    *,
    bins: int = 10,
) -> dict[str, Any]:
    if type(bins) is not int or bins < 1:
        raise V2CalibrationError("bins must be a positive integer")
    if not observations:
        raise V2CalibrationError("orientation reliability requires at least one observation")
    try:
        probabilities = np.asarray([row[0] for row in observations], dtype=np.float64)
        raw_outcomes = np.asarray([row[1] for row in observations], dtype=np.float64)
    except (TypeError, ValueError, OverflowError, IndexError) as exc:
        raise V2CalibrationError(f"reliability observations must be (probability, orientation) pairs: {exc}") from exc
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise V2CalibrationError("reliability probabilities must be finite and in [0, 1]")
    if not np.isfinite(raw_outcomes).all() or np.any((raw_outcomes != -1.0) & (raw_outcomes != 1.0)):
        raise V2CalibrationError("true orientations must be exactly -1 or +1")
    outcomes = raw_outcomes.astype(np.int64)
    if np.any((outcomes != -1) & (outcomes != 1)):
        raise V2CalibrationError("true orientations must be -1 or +1")
    indices = np.minimum((probabilities * bins).astype(np.int64), bins - 1)
    summaries: list[dict[str, float | int]] = []
    gaps: list[float] = []
    for index in range(bins):
        mask = indices == index
        if not np.any(mask):
            continue
        predicted = float(np.mean(probabilities[mask]))
        observed = float(np.mean(outcomes[mask] == 1))
        gap = abs(predicted - observed)
        gaps.append(gap)
        summaries.append({
            "bin": index,
            "n": int(mask.sum()),
            "mean_probability_positive": predicted,
            "observed_positive_frequency": observed,
            "absolute_gap": gap,
        })
    return {
        "n_observations": int(probabilities.size),
        "n_bins": bins,
        "max_calibration_gap": max(gaps, default=math.nan),
        "bins": summaries,
    }
