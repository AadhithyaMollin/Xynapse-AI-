from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from xynapse.loop.v2.features_v2 import build_position_design
from xynapse.loop.v2.meta import MetaPrior
from xynapse.loop.v2.posterior import (
    PosteriorError,
    fit_posterior,
    gaussian_linear_posterior,
)


def _prior(*, pi: float = 0.5) -> MetaPrior:
    return MetaPrior(
        theta=np.asarray([0.8, -0.25], dtype=np.float64),
        tau_A=1.4,
        tau_R=3.2,
        tau_P=2.1,
        sigma2=0.3,
        pi_positive=pi,
        feature_names=("esm_llr", "residual"),
        anchor_indices=(0,),
        residual_indices=(1,),
        anchor_index=0,
        training_assay_ids=("train-a",),
        training_protein_ids=("protein-a",),
        training_cluster_ids=("cluster-a",),
        orientation_responsibilities={"train-a": 0.8},
        response_standardization={"train-a": {"n_labels": 12, "mean": 0.0, "sd": 1.0}},
        log_likelihood_trace=(0.0,),
        jitter_records=(),
        iterations=0,
        converged=True,
        exclusion_protein_sha256="a" * 64,
        exclusion_cluster_sha256="b" * 64,
        config_hash=None,
        dataset_checksums={},
    )


def _design(seed: int = 7, n: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    Z = np.eye(3)[rng.integers(0, 3, size=n)]
    y = 0.4 + X @ np.asarray([0.9, -0.2]) + Z @ np.asarray([0.1, -0.2, 0.15])
    y += rng.normal(scale=0.08, size=n)
    return X, Z, y


def test_closed_form_posterior_and_evidence_match_independent_multivariate_normal() -> None:
    rng = np.random.default_rng(5)
    design = rng.normal(size=(3, 2))
    y = np.asarray([0.25, -0.8, 1.1])
    prior_mean = np.asarray([0.2, -0.4])
    prior_precision = np.asarray([1.3, 2.1])
    sigma2 = 0.7
    actual = gaussian_linear_posterior(
        design,
        y,
        prior_mean=prior_mean,
        prior_precision=prior_precision,
        sigma2=sigma2,
    )
    prior_covariance = np.diag(1.0 / prior_precision)
    evidence_covariance = sigma2 * np.eye(len(y)) + design @ prior_covariance @ design.T
    expected_log_evidence = multivariate_normal.logpdf(y, mean=design @ prior_mean, cov=evidence_covariance)
    expected_covariance = np.linalg.inv(np.diag(prior_precision) + design.T @ design / sigma2)
    expected_mean = expected_covariance @ (
        prior_precision * prior_mean + design.T @ y / sigma2
    )
    assert actual.log_evidence == pytest.approx(expected_log_evidence, abs=1e-10)
    assert np.allclose(actual.mean, expected_mean, atol=1e-10)
    assert np.allclose(actual.covariance, expected_covariance, atol=1e-10)


def test_mid_size_log_evidence_matches_scipy_reference() -> None:
    rng = np.random.default_rng(17)
    design = rng.normal(size=(35, 7))
    y = rng.normal(size=35)
    prior_mean = rng.normal(scale=0.2, size=7)
    prior_precision = np.exp(rng.normal(size=7))
    sigma2 = 0.55
    actual = gaussian_linear_posterior(
        design,
        y,
        prior_mean=prior_mean,
        prior_precision=prior_precision,
        sigma2=sigma2,
    )
    covariance = sigma2 * np.eye(len(y)) + design @ np.diag(1.0 / prior_precision) @ design.T
    expected = multivariate_normal.logpdf(y, mean=design @ prior_mean, cov=covariance)
    assert actual.log_evidence == pytest.approx(expected, abs=1e-9)


def test_orientation_mixture_normalizes_and_updates_from_informative_labels() -> None:
    prior = _prior(pi=0.5)
    X, Z, y = _design(n=40)
    posterior = fit_posterior(prior, X, Z, y, min_labels_for_update=4)
    negative = fit_posterior(prior, X, Z, -y, min_labels_for_update=4)
    assert posterior.updated is True
    assert np.isclose(posterior.weights.sum(), 1.0)
    assert posterior.p_positive > 0.95
    assert negative.p_positive < 0.05
    assert np.allclose(posterior.weights, negative.weights[::-1], atol=1e-10)


def test_extreme_log_evidence_gap_keeps_orientation_weights_finite() -> None:
    prior = replace(_prior(), theta=np.asarray([45.0, 0.0]), sigma2=0.01)
    anchor = np.linspace(-1.0, 1.0, 80)
    X = np.column_stack((anchor, np.zeros_like(anchor)))
    Z = np.zeros((len(anchor), 1), dtype=np.float64)
    y = 2.0 * anchor
    posterior = fit_posterior(prior, X, Z, y)
    assert np.isfinite(posterior.weights).all()
    assert np.isclose(posterior.weights.sum(), 1.0)
    assert posterior.p_positive > 0.999


def test_below_update_threshold_uses_prior_weights_and_ignores_labels() -> None:
    prior = _prior(pi=0.73)
    X, Z, y = _design(n=3)
    first = fit_posterior(prior, X, Z, y, min_labels_for_update=4)
    second = fit_posterior(prior, X, Z, np.asarray([100.0, -50.0, 9.0]), min_labels_for_update=4)
    assert first.updated is False
    assert np.array_equal(first.weights, first.prior_weights)
    assert first.p_positive == pytest.approx(0.73)
    assert np.array_equal(first.weights, second.weights)
    assert np.array_equal(first.components[0].mean, second.components[0].mean)


def test_predictive_mixture_variance_includes_component_uncertainty_and_noise() -> None:
    prior = _prior(pi=0.5)
    X, Z, y = _design()
    posterior = fit_posterior(prior, X, Z, y)
    prediction = posterior.predict(X[:5], Z[:5])
    assert prediction.mean.shape == (5,)
    assert np.all(prediction.epistemic_variance >= 0.0)
    assert np.allclose(prediction.total_variance, prediction.epistemic_variance + prior.sigma2)
    assert np.all(prediction.total_variance >= prediction.epistemic_variance)


def test_position_labels_reduce_same_position_predictive_variance() -> None:
    prior = replace(_prior(), tau_A=50.0, tau_R=50.0, tau_P=0.5)
    positions = np.asarray([1, 1, 1, 1, 1, 10], dtype=np.int64)
    Z = build_position_design(positions, ell=2).matrix
    X = np.zeros((len(positions), len(prior.feature_names)), dtype=np.float64)
    labels = np.asarray([0.25, -0.1, 0.15, -0.3], dtype=np.float64)
    posterior = fit_posterior(prior, X[:4], Z[:4], labels)
    predicted = posterior.predict(X[4:], Z[4:])
    assert predicted.epistemic_variance[0] < predicted.epistemic_variance[1]


def test_prior_tempering_weakens_meta_precision_without_changing_the_fitted_prior() -> None:
    prior = _prior()
    X, Z, y = _design(n=30)
    untempered = fit_posterior(prior, X, Z, y, prior_tempering=1.0)
    tempered = fit_posterior(prior, X, Z, y, prior_tempering=0.5)
    assert np.array_equal(prior.theta, np.asarray([0.8, -0.25]))
    assert np.trace(tempered.components[0].covariance) > np.trace(untempered.components[0].covariance)
    assert prior.tau_A == 1.4 and prior.tau_R == 3.2 and prior.tau_P == 2.1


def test_predictive_moments_can_be_transformed_back_to_assay_units() -> None:
    prior = _prior()
    X, Z, y = _design()
    posterior = fit_posterior(prior, X, Z, y)
    standardized = posterior.predict(X[:4], Z[:4])
    raw = posterior.predict_in_response_units(X[:4], Z[:4])
    assert np.allclose(raw.mean, posterior.response_mean + posterior.response_scale * standardized.mean)
    assert np.allclose(
        raw.total_variance,
        posterior.response_scale**2 * standardized.total_variance,
    )


def test_posterior_draws_match_mean_covariance_and_ts_scale_changes_draw_covariance() -> None:
    prior = _prior()
    X, Z, y = _design(n=45)
    posterior = fit_posterior(prior, X, Z, y)
    component = posterior.components[0]
    rng_one = np.random.default_rng(991)
    rng_four = np.random.default_rng(991)
    draws_one = np.asarray([posterior.sample_parameters(0, rng_one, ts_scale=1.0) for _ in range(6000)])
    draws_four = np.asarray([posterior.sample_parameters(0, rng_four, ts_scale=4.0) for _ in range(6000)])
    assert np.allclose(draws_one.mean(axis=0), component.mean, atol=0.035)
    assert np.allclose(np.cov(draws_one, rowvar=False), component.covariance, atol=0.035)
    assert np.allclose(np.cov(draws_four, rowvar=False), 4.0 * component.covariance, atol=0.08)
    assert np.array_equal(posterior.components[0].covariance, component.covariance)


def test_invalid_posterior_inputs_raise_typed_errors() -> None:
    prior = _prior()
    X, Z, y = _design()
    with pytest.raises(PosteriorError, match="prior_tempering"):
        fit_posterior(prior, X, Z, y, prior_tempering=0.0)
    with pytest.raises(PosteriorError, match="non-finite"):
        fit_posterior(prior, X, Z, np.full_like(y, np.nan))
    with pytest.raises(PosteriorError, match="sigma2"):
        gaussian_linear_posterior(
            np.ones((2, 1)), np.ones(2), prior_mean=np.zeros(1), prior_precision=np.ones(1), sigma2=0.0
        )
