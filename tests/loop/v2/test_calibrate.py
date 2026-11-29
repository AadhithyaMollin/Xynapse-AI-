from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from xynapse.loop.v2.calibrate import (
    V2CalibrationError,
    loo_standardized_residuals,
    loo_variance_inflation,
    mixture_prediction_interval,
    orientation_estimate,
    reliability_summary,
)
from xynapse.loop.v2.meta import MetaPrior
from xynapse.loop.v2.posterior import fit_posterior, gaussian_linear_posterior


def _small_prior() -> MetaPrior:
    return MetaPrior(
        theta=np.asarray([0.7, -0.2]),
        tau_A=1.4,
        tau_R=2.3,
        tau_P=1.8,
        sigma2=0.35,
        pi_positive=0.5,
        feature_names=("esm_llr", "residual"),
        anchor_indices=(0,),
        residual_indices=(1,),
        anchor_index=0,
        training_assay_ids=("training",),
        training_protein_ids=("PTRAIN",),
        training_cluster_ids=("cluster-training",),
        orientation_responsibilities={"training": 0.7},
        response_standardization={"training": {"n_labels": 20, "mean": 0.0, "sd": 1.0}},
        log_likelihood_trace=(0.0,),
        jitter_records=(),
        iterations=0,
        converged=True,
        exclusion_protein_sha256="a" * 64,
        exclusion_cluster_sha256="b" * 64,
        config_hash=None,
        dataset_checksums={},
    )


def _data(seed: int = 19, n: int = 12):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    positions = rng.integers(0, 3, size=n)
    Z = np.eye(3, dtype=np.float64)[positions]
    y = 0.3 + X @ np.asarray([1.1, -0.4]) + Z @ np.asarray([0.15, -0.1, -0.05])
    y += rng.normal(scale=0.13, size=n)
    return X, Z, y


def test_direction_state_uses_the_registered_probability_threshold() -> None:
    assert orientation_estimate(0.97, 4, resolve_probability=0.95, min_labels=4).state == "resolved_positive"
    assert orientation_estimate(0.03, 4, resolve_probability=0.95, min_labels=4).state == "resolved_negative"
    assert orientation_estimate(0.72, 4, resolve_probability=0.95, min_labels=4).state == "ambiguous"
    assert orientation_estimate(0.99, 3, resolve_probability=0.95, min_labels=4).state == "insufficient_data"
    with pytest.raises(V2CalibrationError, match="probability_positive"):
        orientation_estimate(float("nan"), 4)


def test_loo_hat_matrix_residuals_match_independent_brute_force_refits() -> None:
    prior = _small_prior()
    X, Z, y = _data()
    result = loo_standardized_residuals(prior, X, Z, y)
    center = float(np.mean(y))
    median = float(np.median(y))
    scale = max(1.4826 * float(np.median(np.abs(y - median))), 1e-8)
    standardized_y = (y - center) / scale
    design = np.column_stack((np.ones(len(y)), X, Z))
    full = fit_posterior(prior, X, Z, y, min_labels_for_update=1)
    component_index = int(np.argmax(full.weights))
    sign = 1.0 if component_index == 0 else -1.0
    prior_mean = np.zeros(design.shape[1], dtype=np.float64)
    prior_mean[1:3] = sign * prior.theta
    prior_precision = np.asarray([1e-6, prior.tau_A, prior.tau_R] + [prior.tau_P] * Z.shape[1])
    refit_residuals = []
    for omitted in range(len(y)):
        keep = np.arange(len(y)) != omitted
        refit = gaussian_linear_posterior(
            design[keep],
            standardized_y[keep],
            prior_mean=prior_mean,
            prior_precision=prior_precision,
            sigma2=prior.sigma2,
        )
        predictive_mean = float(design[omitted] @ refit.mean)
        predictive_variance = prior.sigma2 + float(design[omitted] @ refit.covariance @ design[omitted])
        refit_residuals.append((standardized_y[omitted] - predictive_mean) / np.sqrt(predictive_variance))
    assert result.map_component == component_index
    assert np.allclose(result.standardized_residuals, refit_residuals, atol=1e-9, rtol=1e-9)

    kappa, summary = loo_variance_inflation(
        prior, X, Z, y, min_labels=8, inflation_clip=(0.5, 4.0)
    )
    assert summary is not None
    assert kappa == pytest.approx(np.clip(np.mean(np.square(refit_residuals)), 0.5, 4.0))
    below_minimum, no_summary = loo_variance_inflation(prior, X[:7], Z[:7], y[:7], min_labels=8)
    assert below_minimum == 1.0 and no_summary is None


def test_mixture_intervals_match_monte_carlo_central_quantiles(v2_fixture) -> None:
    prior = v2_fixture["prior"]
    features = v2_fixture["features"]
    labels = v2_fixture["labels"]
    X = features.X
    Z = np.eye(5, dtype=np.float64)[features.positions - 1]
    labeled = features.row_keys[:9]
    y = np.asarray([labels[key] for key in labeled])
    posterior = fit_posterior(
        prior,
        X[:9],
        Z[:9],
        y,
        min_labels_for_update=4,
    )
    target_X = X[12:13]
    target_Z = Z[12:13]
    lower, upper = mixture_prediction_interval(posterior, target_X, target_Z, nominal=0.8)

    rng = np.random.default_rng(2026)
    n_draws = 60000
    component_ids = rng.choice(2, size=n_draws, p=posterior.weights)
    outcomes = np.empty(n_draws, dtype=np.float64)
    design = np.column_stack((np.ones(1), target_X, target_Z))[0]
    for component_id in (0, 1):
        selected = np.flatnonzero(component_ids == component_id)
        component = posterior.components[component_id]
        factor = np.linalg.cholesky(component.covariance)
        parameters = component.mean + rng.standard_normal((len(selected), len(component.mean))) @ factor.T
        standardized = parameters @ design + rng.normal(scale=np.sqrt(posterior.sigma2), size=len(selected))
        outcomes[selected] = posterior.response_mean + posterior.response_scale * standardized
    expected = np.quantile(outcomes, [0.1, 0.9])
    assert lower[0] == pytest.approx(expected[0], abs=0.025)
    assert upper[0] == pytest.approx(expected[1], abs=0.025)


def test_orientation_posterior_moves_toward_informative_positive_labels(v2_fixture) -> None:
    base_prior = v2_fixture["prior"]
    theta = base_prior.theta.copy()
    theta[0] = 2.0
    prior = replace(base_prior, theta=theta, tau_A=10.0, tau_R=10.0, tau_P=10.0, sigma2=0.1)
    features = v2_fixture["features"]
    x = features.X
    z = np.eye(5, dtype=np.float64)[features.positions - 1]
    anchor_order = np.argsort(x[:, 0])
    selected = anchor_order
    y = 5.0 * x[selected, 0]
    probabilities = [0.5]
    for count in (4, 8, 12, 20):
        posterior = fit_posterior(prior, x[selected[:count]], z[selected[:count]], y[:count], min_labels_for_update=4)
        probabilities.append(posterior.p_positive)
    assert probabilities[-1] > probabilities[0]
    assert probabilities[-1] > 0.95


def test_orientation_reliability_reports_empirical_frequency_and_max_gap() -> None:
    observations = [(0.9, 1)] * 90 + [(0.1, -1)] * 90
    report = reliability_summary(observations, bins=10)
    assert report["n_observations"] == 180
    assert report["n_bins"] == 10
    assert report["max_calibration_gap"] == pytest.approx(0.1)
    assert sum(row["n"] for row in report["bins"]) == 180
    with pytest.raises(V2CalibrationError, match=r"exactly -1 or \+1"):
        reliability_summary([(0.5, 1.5)])
