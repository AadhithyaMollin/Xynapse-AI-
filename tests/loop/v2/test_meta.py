from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from xynapse.loop.v2.meta import (
    AssayData,
    MetaFitError,
    _component_pair,
    _prior_precision,
    _spearman_sign,
    _validate_assays,
    fit_meta,
)


def _fixture_assays(
    *,
    n_assays: int = 32,
    n_rows: int = 48,
    seed: int = 23,
    all_positive: bool = False,
    constant_y: bool = False,
) -> tuple[list[AssayData], np.ndarray, list[int]]:
    rng = np.random.default_rng(seed)
    truth = np.asarray([1.45, 0.32, -0.18], dtype=np.float64)
    feature_names = ("esm_llr", "residual_a", "residual_b")
    assays: list[AssayData] = []
    orientations: list[int] = []
    positive_count = int(round(0.65 * n_assays))
    labels = [1] * positive_count + [-1] * (n_assays - positive_count)
    if not all_positive:
        rng.shuffle(labels)
    else:
        labels = [1] * n_assays
    for index in range(n_assays):
        X = rng.normal(size=(n_rows, 3))
        positions = rng.integers(0, 4, size=n_rows)
        Z = np.eye(4, dtype=np.float64)[positions]
        orientation = labels[index]
        delta = rng.normal(scale=np.asarray([0.22, 0.12, 0.12]), size=3)
        random_position = rng.normal(scale=0.12, size=4)
        y = 0.25 + X @ (orientation * truth + delta) + Z @ random_position
        if not constant_y:
            y += rng.normal(scale=0.12, size=n_rows)
        else:
            y.fill(2.0)
        assays.append(
            AssayData(
                assay_id=f"assay-{index:03d}",
                protein_id=f"protein-{index:03d}",
                cluster_id=f"cluster-{index:03d}",
                X=X,
                Z=Z,
                y=y,
                feature_names=feature_names,
                anchor_indices=(0,),
                residual_indices=(1, 2),
            )
        )
        orientations.append(orientation)
    return assays, truth, orientations


@pytest.mark.parametrize(("n_rows", "n_features", "n_positions"), [(3, 2, 1), (40, 5, 4)])
def test_meta_component_evidence_matches_independent_multivariate_normal(
    n_rows: int, n_features: int, n_positions: int
) -> None:
    rng = np.random.default_rng(n_rows + n_features)
    X = rng.normal(size=(n_rows, n_features))
    Z = rng.normal(size=(n_rows, n_positions))
    y = rng.normal(size=n_rows)
    names = ("esm_llr",) + tuple(f"residual-{index}" for index in range(n_features - 1))
    assay = AssayData("evidence", "protein", "cluster", X, Z, y, names, (0,), tuple(range(1, n_features)))
    state = _validate_assays([assay], set(), set())[0][0]
    theta = np.linspace(0.25, 0.05, n_features)
    tau_A, tau_R, tau_P, sigma2 = 1.7, 2.4, 3.1, 0.65
    precision = _prior_precision(n_features, n_positions, (0,), tuple(range(1, n_features)), tau_A, tau_R, tau_P)
    positive, _, _ = _component_pair(state, theta, precision, sigma2, n_features, 0, [])
    prior_mean = np.zeros(1 + n_features + n_positions)
    prior_mean[1 : 1 + n_features] = theta
    covariance = sigma2 * np.eye(n_rows) + state.design @ np.diag(1.0 / precision) @ state.design.T
    expected = multivariate_normal.logpdf(state.y, mean=state.design @ prior_mean, cov=covariance)
    assert positive.log_evidence == pytest.approx(expected, abs=1e-8)


def test_exact_em_recovers_planted_directional_meta_prior_and_is_monotone() -> None:
    assays, truth, orientations = _fixture_assays()
    fitted = fit_meta(assays, em_max_iter=120, em_tol=1e-7)
    cosine = float(fitted.theta @ truth / (np.linalg.norm(fitted.theta) * np.linalg.norm(truth)))
    assert cosine > 0.95
    assert abs(fitted.pi_positive - 0.65) < 0.1
    assert fitted.theta[fitted.anchor_index] >= 0.0
    assert all(
        fitted.orientation_responsibilities[assay.assay_id] > 0.95
        for assay, orientation in zip(assays, orientations, strict=True)
        if orientation == 1
    )
    assert all(
        fitted.orientation_responsibilities[assay.assay_id] < 0.05
        for assay, orientation in zip(assays, orientations, strict=True)
        if orientation == -1
    )
    differences = np.diff(fitted.log_likelihood_trace)
    assert np.all(differences >= -1e-8)
    assert fitted.iterations <= 120
    assert fitted.tau_A > 0.0 and fitted.tau_R > 0.0 and fitted.tau_P > 0.0 and fitted.sigma2 > 0.0


def test_em_is_bitwise_deterministic_and_assay_order_invariant() -> None:
    assays, _, _ = _fixture_assays(n_assays=18, n_rows=32)
    first = fit_meta(assays, em_max_iter=60)
    second = fit_meta(list(reversed(assays)), em_max_iter=60)
    assert np.array_equal(first.theta, second.theta)
    assert first.tau_A == second.tau_A
    assert first.tau_R == second.tau_R
    assert first.tau_P == second.tau_P
    assert first.sigma2 == second.sigma2
    assert first.pi_positive == second.pi_positive
    assert first.log_likelihood_trace == second.log_likelihood_trace
    assert first.to_dict() == second.to_dict()


def test_one_assay_collinear_low_n_and_constant_response_are_supported() -> None:
    assays, _, _ = _fixture_assays(n_assays=1, n_rows=2, constant_y=True)
    assay = assays[0]
    X = assay.X.copy()
    X[:, 1] = X[:, 0]
    X[:, 2] = 0.0
    degenerate = replace(assay, X=X)
    fitted = fit_meta([degenerate], em_max_iter=6)
    assert np.isfinite(fitted.theta).all()
    assert 0.02 <= fitted.pi_positive <= 0.98
    assert all(np.isfinite(value) for value in fitted.log_likelihood_trace)


def test_one_orientation_reaches_probability_clamp() -> None:
    assays, _, _ = _fixture_assays(n_assays=10, n_rows=40, all_positive=True)
    fitted = fit_meta(assays, em_max_iter=60)
    assert fitted.pi_positive == 0.98
    assert fitted.theta[0] >= 0.0


def test_canonical_anchor_orientation_handles_assays_flipped_against_esm() -> None:
    positive, _, _ = _fixture_assays(n_assays=10, n_rows=40, all_positive=True)
    flipped = [replace(assay, y=-assay.y) for assay in positive]
    fitted = fit_meta(flipped, em_max_iter=60)
    assert fitted.theta[fitted.anchor_index] >= 0.0
    assert fitted.pi_positive == 0.02
    assert all(value < 0.05 for value in fitted.orientation_responsibilities.values())


def test_exclusion_assertion_rejects_protein_or_cluster_membership() -> None:
    assays, _, _ = _fixture_assays(n_assays=4, n_rows=12)
    with pytest.raises(MetaFitError, match="exclude_proteins"):
        fit_meta(assays, exclude_proteins={assays[0].protein_id})
    with pytest.raises(MetaFitError, match="exclude_clusters"):
        fit_meta(assays, exclude_clusters={assays[0].cluster_id})


def test_excluded_assay_labels_cannot_change_a_fit_that_does_not_include_it() -> None:
    assays, _, _ = _fixture_assays(n_assays=8, n_rows=18)
    excluded = AssayData(
        "held-out-assay", "held-out-protein", "held-out-cluster",
        assays[0].X, assays[0].Z, assays[0].y,
        assays[0].feature_names, assays[0].anchor_indices, assays[0].residual_indices,
    )
    first = fit_meta(assays, exclude_proteins={excluded.protein_id}, exclude_clusters={excluded.cluster_id})
    changed = replace(excluded, y=np.flip(excluded.y).copy())
    second = fit_meta(assays, exclude_proteins={changed.protein_id}, exclude_clusters={changed.cluster_id})
    assert first.to_dict() == second.to_dict()
    with pytest.raises(MetaFitError, match="in exclude_proteins"):
        fit_meta([*assays, changed], exclude_proteins={changed.protein_id})


def test_initialization_uses_spearman_sign_for_nonlinear_anchor_relationships() -> None:
    anchor = np.asarray([0.0, 1.0, 2.0, 3.0, 100.0])
    labels = np.asarray([0.0, 1.0, 2.0, 100.0, 3.0])
    assert np.corrcoef(anchor, labels)[0, 1] < 0.0
    assert _spearman_sign(anchor, labels) == 1.0
    assert _spearman_sign(anchor, -labels) == -1.0


def test_meta_rejects_nonfinite_data_and_inconsistent_feature_maps() -> None:
    assays, _, _ = _fixture_assays(n_assays=3, n_rows=10)
    bad = replace(assays[0], y=np.full(assays[0].y.shape, np.nan))
    with pytest.raises(MetaFitError, match="NaN/inf"):
        fit_meta([bad, *assays[1:]])
    bad = replace(assays[0], feature_names=("other", "residual_a", "residual_b"))
    with pytest.raises(MetaFitError, match="canonical anchor"):
        fit_meta([bad, *assays[1:]])
