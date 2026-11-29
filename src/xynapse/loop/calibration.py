"""Lightweight normal-interval calibration utilities for Lab Loop episodes."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from .schema import LoopInputError


class CalibrationError(LoopInputError):
    """Calibration records or interval parameters violate the contract."""


def _positive_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise CalibrationError(f"{name} must be a finite positive number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise CalibrationError(f"{name} must be a finite positive number, got {value!r}")
    return numeric


def _probability(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise CalibrationError(f"{name} must be strictly between 0 and 1, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or not 0.0 < numeric < 1.0:
        raise CalibrationError(f"{name} must be strictly between 0 and 1, got {value!r}")
    return numeric


def _finite_vector(values: Any, name: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CalibrationError(f"{name} must be a numeric vector: {exc}") from exc
    if not np.isfinite(array).all():
        row = int(np.flatnonzero(~np.isfinite(array))[0])
        raise CalibrationError(f"{name} contains a non-finite value at row {row}")
    return array


def prediction_interval(
    mean: Any,
    total_variance: Any,
    *,
    nominal: float = 0.80,
    variance_inflation: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return central normal prediction-interval bounds in assay units."""
    probability = _probability(nominal, "nominal")
    inflation = _positive_finite(variance_inflation, "variance_inflation")
    means = _finite_vector(mean, "mean")
    variances = _finite_vector(total_variance, "total_variance")
    if means.size != variances.size:
        raise CalibrationError(f"mean and total_variance lengths differ: {means.size} and {variances.size}")
    if np.any(variances <= 0.0):
        row = int(np.flatnonzero(variances <= 0.0)[0])
        raise CalibrationError(f"total_variance must be positive at row {row}, got {variances[row]!r}")
    z_value = float(norm.ppf((1.0 + probability) / 2.0))
    half_width = z_value * np.sqrt(variances) * inflation
    return means - half_width, means + half_width


def empirical_coverage(values: Any, lower: Any, upper: Any) -> float:
    """Compute the fraction of finite observations contained in closed bounds."""
    observed = _finite_vector(values, "values")
    lower_bounds = _finite_vector(lower, "lower")
    upper_bounds = _finite_vector(upper, "upper")
    if observed.size == 0:
        raise CalibrationError("coverage requires at least one observation")
    if observed.size != lower_bounds.size or observed.size != upper_bounds.size:
        raise CalibrationError(
            f"coverage vector lengths differ: values={observed.size}, lower={lower_bounds.size}, upper={upper_bounds.size}"
        )
    if np.any(lower_bounds > upper_bounds):
        row = int(np.flatnonzero(lower_bounds > upper_bounds)[0])
        raise CalibrationError(f"lower bound exceeds upper bound at row {row}")
    return float(np.mean((observed >= lower_bounds) & (observed <= upper_bounds))) if observed.size else math.nan


def estimate_variance_inflation_from_standardized_residuals(
    standardized_absolute_residuals: Any,
    *,
    nominal: float = 0.80,
) -> float:
    """Fit the nominal scale from absolute standardized dev residuals.

    This is the deterministic reduction used when dev-only residuals are
    checkpointed by assay block. Callers remain responsible for ensuring that
    the source episodes are from the dev split.
    """
    probability = _probability(nominal, "nominal")
    residuals = _finite_vector(standardized_absolute_residuals, "standardized_absolute_residuals")
    if residuals.size == 0:
        raise CalibrationError("standardized_absolute_residuals contains no dev predictions")
    if np.any(residuals < 0.0):
        row = int(np.flatnonzero(residuals < 0.0)[0])
        raise CalibrationError(f"standardized_absolute_residuals must be non-negative at row {row}")
    z_value = float(norm.ppf((1.0 + probability) / 2.0))
    inflation = float(np.quantile(residuals, probability) / z_value)
    if not math.isfinite(inflation) or inflation <= 0.0:
        raise CalibrationError(f"estimated variance_inflation is not finite and positive: {inflation!r}")
    return inflation


def estimate_variance_inflation(
    episode_records: pd.DataFrame,
    *,
    nominal: float = 0.80,
) -> float:
    """Fit one dev-only scale from per-prediction episode records.

    Required columns are ``split``, ``value``, ``mean``, and
    ``total_variance``. This function intentionally rejects any non-dev row,
    preventing accidental fitting on held-out test episodes. The fitted value
    is the nominal quantile of absolute standardized residuals divided by the
    corresponding normal quantile; it may be below one when base intervals are
    over-dispersed.
    """
    probability = _probability(nominal, "nominal")
    if not isinstance(episode_records, pd.DataFrame):
        raise CalibrationError(
            f"episode_records must be a pandas DataFrame with dev split labels, got {type(episode_records).__name__}"
        )
    required = ("split", "value", "mean", "total_variance")
    missing = [column for column in required if column not in episode_records.columns]
    if missing:
        raise CalibrationError(f"episode_records is missing required columns {missing}")
    if episode_records.empty:
        raise CalibrationError("episode_records contains no dev predictions")
    non_dev = episode_records["split"].astype("string").ne("dev").fillna(True)
    if non_dev.any():
        row = int(np.flatnonzero(non_dev.to_numpy())[0])
        raise CalibrationError(
            f"episode_records row {row} has split {episode_records.iloc[row]['split']!r}; dev-only records are required"
        )
    values = _finite_vector(episode_records["value"], "episode_records.value")
    means = _finite_vector(episode_records["mean"], "episode_records.mean")
    variances = _finite_vector(episode_records["total_variance"], "episode_records.total_variance")
    if values.size != means.size or values.size != variances.size:
        raise CalibrationError("episode_records value, mean, and total_variance columns have inconsistent lengths")
    if np.any(variances <= 0.0):
        row = int(np.flatnonzero(variances <= 0.0)[0])
        raise CalibrationError(f"episode_records.total_variance must be positive at row {row}")
    standardized_absolute_residual = np.abs(values - means) / np.sqrt(variances)
    return estimate_variance_inflation_from_standardized_residuals(
        standardized_absolute_residual,
        nominal=probability,
    )
