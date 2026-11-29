from __future__ import annotations

import numpy as np
import pytest

from xynapse.loop.model import GroupedBayesianLinear, ModelFitError, rank_one_covariance_update


def _fit_fixed(x: np.ndarray, y: np.ndarray, *, tau_a: float = 0.3, tau_r: float = 1.7,
               sigma2: float = 0.8, min_labels: int = 1000) -> GroupedBayesianLinear:
    return GroupedBayesianLinear(
        tau_A=tau_a,
        tau_R=tau_r,
        sigma2=sigma2,
        min_labels_for_evidence_fit=min_labels,
        optimize_evidence=False,
    ).fit(x, y, anchor_indices=(0,), residual_indices=tuple(range(1, x.shape[1])))


def test_fixed_precision_posterior_matches_independent_closed_form() -> None:
    x = np.array([[1.0, 0.2, -0.5], [-0.3, 1.2, 0.7], [0.4, -0.8, 0.1], [1.1, 0.3, 0.9]])
    y = np.array([2.0, -0.5, 1.4, 0.2])
    tau_a, tau_r, sigma2 = 0.7, 0.7, 0.7
    model = GroupedBayesianLinear(
        tau_A=tau_a, tau_R=tau_r, sigma2=sigma2, min_labels_for_evidence_fit=10,
        optimize_evidence=False,
    ).fit(x, y, anchor_indices=(0,), residual_indices=(1, 2))
    centered = y - y.mean()
    penalty = np.diag([tau_a, tau_r, tau_r])
    expected = np.linalg.solve(x.T @ x + sigma2 * penalty, x.T @ centered)
    np.testing.assert_allclose(model.weights_, expected, rtol=1e-12, atol=1e-12)
    assert model.intercept_ == pytest.approx(y.mean())


def test_posterior_predictive_epistemic_variance_matches_monte_carlo() -> None:
    rng = np.random.default_rng(704)
    x = rng.normal(size=(12, 3))
    y = rng.normal(size=12)
    model = _fit_fixed(x, y)
    query = np.array([[0.3, -1.1, 0.7]])
    expected = float(model.predict(query).epistemic_variance[0])
    draws = rng.multivariate_normal(model.weights_, model.posterior_covariance_, size=40_000)
    sampled = query @ draws.T
    observed = float(np.var(sampled, ddof=1))
    assert observed == pytest.approx(expected, rel=0.025)


def test_rank_one_covariance_update_matches_refitting_with_added_row() -> None:
    x = np.array([[1.0, 0.1], [-0.4, 0.7], [0.3, -1.2]])
    y = np.array([1.2, -0.4, 0.7])
    hypothetical = np.array([0.6, 0.9])
    model = _fit_fixed(x, y)
    updated = rank_one_covariance_update(model.posterior_covariance_, hypothetical, model.sigma2_)
    refit = _fit_fixed(np.vstack((x, hypothetical)), np.append(y, 3.0))
    np.testing.assert_allclose(updated, refit.posterior_covariance_, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(model.update_covariance(hypothetical), updated, rtol=0, atol=0)


def test_epistemic_variance_never_increases_after_rank_one_updates() -> None:
    rng = np.random.default_rng(91)
    candidate_x = rng.normal(size=(30, 4))
    model = _fit_fixed(np.empty((0, 4)), np.empty(0))
    covariance = model.posterior_covariance_.copy()
    previous = np.einsum("ij,jk,ik->i", candidate_x, covariance, candidate_x)
    for row in candidate_x[:12]:
        covariance = rank_one_covariance_update(covariance, row, model.sigma2_)
        current = np.einsum("ij,jk,ik->i", candidate_x, covariance, candidate_x)
        assert np.all(current <= previous + 1e-12)
        previous = current


def test_anchor_structure_recovers_held_out_rank_with_twenty_labels() -> None:
    rng = np.random.default_rng(24)
    train_x = rng.normal(size=(20, 3))
    train_y = 2.5 + 2.0 * train_x[:, 0] + rng.normal(scale=0.25, size=len(train_x))
    test_x = rng.normal(size=(200, 3))
    test_y = 2.5 + 2.0 * test_x[:, 0] + rng.normal(scale=0.25, size=len(test_x))
    model = GroupedBayesianLinear(
        tau_A=0.01, tau_R=100.0, sigma2=0.2, min_labels_for_evidence_fit=5, optimize_evidence=False,
    ).fit(train_x, train_y, anchor_indices=(0,), residual_indices=(1, 2))
    from scipy.stats import spearmanr

    rho = float(spearmanr(model.predict(test_x).mean, test_y).statistic)
    assert rho > 0.90  # The signal-to-noise ratio is planted high; this threshold allows substantial rank noise.


def test_evidence_fit_recovers_noise_scale_and_never_loses_to_default() -> None:
    rng = np.random.default_rng(2026)
    x = rng.normal(size=(120, 2))
    true_noise_variance = 0.16
    y = 1.2 + x @ np.array([0.9, -0.55]) + rng.normal(scale=np.sqrt(true_noise_variance), size=len(x))
    model = GroupedBayesianLinear(
        tau_A=0.2, tau_R=2.0, sigma2=1.0, min_labels_for_evidence_fit=5, optimize_evidence=True,
    ).fit(x, y, anchor_indices=(0,), residual_indices=(1,))
    assert true_noise_variance / 2 <= model.sigma2_ <= true_noise_variance * 2
    assert model.log_marginal_likelihood_ >= model.default_log_marginal_likelihood_ - 1e-10
    assert model.optimizer_restarts_


def test_row_permutation_and_positive_label_scaling_invariances() -> None:
    rng = np.random.default_rng(16)
    x = rng.normal(size=(18, 3))
    y = 2.0 + x @ np.array([0.8, -0.4, 0.1]) + rng.normal(scale=0.2, size=18)
    model = _fit_fixed(x, y, min_labels=5)
    order = rng.permutation(len(y))
    permuted = _fit_fixed(x[order], y[order], min_labels=5)
    np.testing.assert_allclose(model.weights_, permuted.weights_, rtol=0, atol=1e-12)
    np.testing.assert_allclose(model.posterior_covariance_, permuted.posterior_covariance_, rtol=0, atol=1e-12)

    scaled = _fit_fixed(x, 3.5 * y, min_labels=5)
    np.testing.assert_allclose(scaled.predict(x).mean, 3.5 * model.predict(x).mean, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scaled.posterior_covariance_, 3.5**2 * model.posterior_covariance_, rtol=1e-12, atol=1e-12)
    original_prediction = model.predict(x)
    scaled_prediction = scaled.predict(x)
    np.testing.assert_allclose(scaled_prediction.epistemic_variance,
                               3.5**2 * original_prediction.epistemic_variance, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scaled_prediction.total_variance,
                               3.5**2 * original_prediction.total_variance, rtol=1e-12, atol=1e-12)
    assert scaled.sigma2_ == pytest.approx(3.5**2 * model.sigma2_)


def test_appending_an_all_zero_feature_does_not_change_predictions() -> None:
    rng = np.random.default_rng(8)
    x = rng.normal(size=(10, 2))
    y = rng.normal(size=10)
    base = _fit_fixed(x, y)
    extended = GroupedBayesianLinear(
        tau_A=0.3, tau_R=1.7, sigma2=0.8, min_labels_for_evidence_fit=1000, optimize_evidence=False,
    ).fit(np.column_stack((x, np.zeros(len(x)))), y, anchor_indices=(0,), residual_indices=(1, 2))
    query = rng.normal(size=(7, 2))
    np.testing.assert_allclose(base.predict(query).mean, extended.predict(np.column_stack((query, np.zeros(len(query))))).mean,
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(base.predict(query).epistemic_variance,
                               extended.predict(np.column_stack((query, np.zeros(len(query))))).epistemic_variance,
                               rtol=1e-12, atol=1e-12)


def test_prior_one_label_constant_labels_collinear_and_single_feature_are_finite() -> None:
    prior = _fit_fixed(np.empty((0, 1)), np.empty(0))
    prior_prediction = prior.predict(np.array([[0.0], [1.0]]))
    assert np.all(np.isfinite(prior_prediction.mean))
    assert prior_prediction.epistemic_variance[0] == 0.0
    assert prior_prediction.epistemic_variance[1] > 0.0

    one = _fit_fixed(np.array([[1.0]]), np.array([4.0]))
    assert np.isfinite(one.predict(np.array([[0.5]])).total_variance[0])

    x = np.arange(6, dtype=float).reshape(6, 1)
    constant = _fit_fixed(np.column_stack((x, x * 2, x)), np.full(6, 5.0))
    assert np.allclose(constant.predict(np.column_stack((x, x * 2, x))).mean, 5.0)
    assert np.isfinite(constant.posterior_covariance_).all()

    collinear = _fit_fixed(np.column_stack((x, x)), np.sin(x[:, 0]))
    assert np.isfinite(collinear.weights_).all()
    assert np.isfinite(collinear.posterior_covariance_).all()


def test_invalid_nonfinite_inputs_raise_typed_actionable_errors() -> None:
    with pytest.raises(ModelFitError, match="X and y must be numeric arrays"):
        _fit_fixed(np.array([["not-a-number"]]), np.array([1.0]))
    with pytest.raises(ModelFitError, match="integer column positions"):
        GroupedBayesianLinear().fit(np.ones((2, 1)), np.ones(2), anchor_indices=(0.5,), residual_indices=())
    with pytest.raises(ModelFitError, match="X contains a non-finite value at row 1, column 0"):
        _fit_fixed(np.array([[0.0], [np.inf]]), np.array([1.0, 2.0]))
    with pytest.raises(ModelFitError, match="y contains a non-finite assay value at row 1"):
        _fit_fixed(np.array([[0.0], [1.0]]), np.array([1.0, np.nan]))
    with pytest.raises(ModelFitError, match="prediction X contains a non-finite value"):
        _fit_fixed(np.ones((2, 1)), np.ones(2)).predict(np.array([[np.nan]]))
    with pytest.raises(ModelFitError, match="noise_variance must be finite and positive"):
        rank_one_covariance_update(np.eye(2), np.ones(2), 0.0)


def test_sklearn_bayesian_ridge_posterior_cross_check() -> None:
    sklearn = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(310)
    x = rng.normal(size=(80, 4))
    x -= x.mean(axis=0)
    y = 1.7 + x @ np.array([0.7, -0.2, 0.4, 0.1]) + rng.normal(scale=0.3, size=len(x))
    reference = sklearn.BayesianRidge(compute_score=True, max_iter=300, tol=1e-10).fit(x, y)
    model = GroupedBayesianLinear(
        tau_A=float(reference.lambda_), tau_R=float(reference.lambda_),
        sigma2=1.0 / float(reference.alpha_), min_labels_for_evidence_fit=1000,
        optimize_evidence=False,
    ).fit(x, y, anchor_indices=range(x.shape[1]), residual_indices=())
    np.testing.assert_allclose(model.weights_, reference.coef_, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(model.posterior_covariance_, reference.sigma_, rtol=1e-8, atol=1e-8)
    assert model.intercept_ == pytest.approx(reference.intercept_, abs=1e-10)
