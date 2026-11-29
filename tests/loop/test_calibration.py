from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from xynapse.loop.calibration import (
    CalibrationError,
    empirical_coverage,
    estimate_variance_inflation,
    estimate_variance_inflation_from_standardized_residuals,
    prediction_interval,
)


def test_gaussian_interval_coverage_is_near_the_nominal_level() -> None:
    rng = np.random.default_rng(442)
    nominal = 0.80
    values = rng.normal(size=50_000)
    mean = np.zeros_like(values)
    lower, upper = prediction_interval(mean, np.ones_like(values), nominal=nominal)
    coverage = empirical_coverage(values, lower, upper)
    standard_error = np.sqrt(nominal * (1.0 - nominal) / values.size)
    assert abs(coverage - nominal) <= 3.0 * standard_error


def test_dev_only_variance_inflation_recovers_a_planted_scale() -> None:
    rng = np.random.default_rng(54)
    planted = 1.65
    values = rng.normal(scale=planted, size=80_000)
    records = pd.DataFrame({
        "split": "dev",
        "value": values,
        "mean": np.zeros(values.size),
        "total_variance": np.ones(values.size),
    })
    estimated = estimate_variance_inflation(records, nominal=0.80)
    standardized = np.abs(values)
    checkpoint_estimated = estimate_variance_inflation_from_standardized_residuals(standardized, nominal=0.80)
    assert checkpoint_estimated == estimated
    assert estimated == pytest.approx(planted, abs=0.025)


def test_interval_bounds_and_coverage_match_naive_calculation() -> None:
    mean = np.array([-1.0, 0.5, 2.0, 4.0])
    total_variance = np.array([0.25, 1.0, 4.0, 0.5])
    nominal = 0.80
    inflation = 1.3
    lower, upper = prediction_interval(mean, total_variance, nominal=nominal, variance_inflation=inflation)
    z_value = float(norm.ppf((1.0 + nominal) / 2.0))
    half_width = z_value * np.sqrt(total_variance) * inflation
    np.testing.assert_allclose(lower, mean - half_width, rtol=0, atol=0)
    np.testing.assert_allclose(upper, mean + half_width, rtol=0, atol=0)

    observed = np.array([-1.4, 0.5, 4.0, 8.0])
    naive = sum(lo <= value <= hi for value, lo, hi in zip(observed, lower, upper)) / len(observed)
    assert empirical_coverage(observed, lower, upper) == naive


def test_inflation_rejects_non_dev_or_missing_episode_records() -> None:
    with pytest.raises(CalibrationError, match="no dev predictions"):
        estimate_variance_inflation_from_standardized_residuals([])
    with pytest.raises(CalibrationError, match="must be non-negative"):
        estimate_variance_inflation_from_standardized_residuals([1.0, -0.1])
    with pytest.raises(CalibrationError, match="missing required columns"):
        estimate_variance_inflation(pd.DataFrame({"value": [1.0]}))
    records = pd.DataFrame({
        "split": ["dev", "test"], "value": [0.1, 0.2], "mean": [0.0, 0.0],
        "total_variance": [1.0, 1.0],
    })
    with pytest.raises(CalibrationError, match="dev-only records are required"):
        estimate_variance_inflation(records)
    with pytest.raises(CalibrationError, match="no dev predictions"):
        estimate_variance_inflation(pd.DataFrame(columns=("split", "value", "mean", "total_variance")))


def test_calibration_rejects_nonfinite_misaligned_or_invalid_variance_inputs() -> None:
    with pytest.raises(CalibrationError, match="total_variance must be positive at row 0"):
        prediction_interval([0.0], [0.0])
    with pytest.raises(CalibrationError, match="lengths differ"):
        prediction_interval([0.0, 1.0], [1.0])
    with pytest.raises(CalibrationError, match="mean contains a non-finite value at row 0"):
        prediction_interval([np.nan], [1.0])
    with pytest.raises(CalibrationError, match="lower bound exceeds upper bound at row 0"):
        empirical_coverage([0.0], [1.0], [-1.0])
    with pytest.raises(CalibrationError, match="coverage requires at least one observation"):
        empirical_coverage([], [], [])
