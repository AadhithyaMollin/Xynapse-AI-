from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from xynapse.loop.columns import TIER1_FEATURE_COLUMNS
from xynapse.loop.v2.features_v2 import V2FeatureError, build_feature_matrices, build_position_design


def _pool(*, frozen: bool = True) -> pd.DataFrame:
    rows = []
    for position, wt, mutants in ((1, "A", ("C", "D", "E")), (3, "C", ("A", "D", "E"))):
        for index, mutant in enumerate(mutants):
            row = {
                "protein_id": "PTEST",
                "position": position,
                "wt": wt,
                "mut": mutant,
            }
            for column_index, column in enumerate(TIER1_FEATURE_COLUMNS):
                if column == "wt":
                    row[column] = wt
                elif column == "mut":
                    row[column] = mutant
                else:
                    row[column] = float(position * 0.2 + index * 0.13 + column_index * 0.03)
            if frozen:
                row["ddg_pred"] = float(index - 1)
                row["p_impact"] = float(index) / 2.0
            rows.append(row)
    return pd.DataFrame(rows)


def test_track_l_is_label_free_and_ignores_frozen_outputs() -> None:
    pool = _pool()
    design = build_feature_matrices(pool, track="L")
    assert design.feature_names[0] == "esm_llr"
    assert design.anchor_indices == (0,)
    assert len(design.residual_indices) == design.X.shape[1] - 1
    assert not {"ddg_pred", "p_impact", "logit_p_impact"}.intersection(design.feature_names)
    assert design.X.shape[0] == len(pool)
    assert np.isfinite(design.X).all()


def test_pool_standardization_is_row_order_invariant() -> None:
    pool = _pool()
    first = build_feature_matrices(pool, track="L")
    shuffled = pool.sample(frac=1.0, random_state=19).reset_index(drop=True)
    second = build_feature_matrices(shuffled, track="L")
    assert np.array_equal(first.means, second.means)
    assert np.array_equal(first.scales, second.scales)
    first_by_key = {key: first.X[index] for index, key in enumerate(first.row_keys)}
    second_by_key = {key: second.X[index] for index, key in enumerate(second.row_keys)}
    assert all(np.array_equal(first_by_key[key], second_by_key[key]) for key in first_by_key)


def test_track_f_has_frozen_anchors_and_requires_both_outputs() -> None:
    pool = _pool()
    design = build_feature_matrices(pool, track="F")
    assert design.feature_names[:3] == ("ddg_pred", "logit_p_impact", "esm_llr")
    with pytest.raises(V2FeatureError, match="missing required columns"):
        build_feature_matrices(pool.drop(columns="p_impact"), track="F")


def test_bad_pool_rows_fail_loudly() -> None:
    pool = _pool()
    with pytest.raises(V2FeatureError, match="duplicate mutation key"):
        build_feature_matrices(pd.concat([pool, pool.iloc[[0]]], ignore_index=True))
    invalid = pool.copy()
    invalid.loc[0, "position"] = 0
    with pytest.raises(V2FeatureError, match="positive"):
        build_feature_matrices(invalid)
    invalid = pool.copy()
    invalid.loc[0, "esm_llr"] = np.inf
    with pytest.raises(V2FeatureError, match="infinite"):
        build_feature_matrices(invalid)
    invalid = pool.copy()
    invalid.loc[1, "wt"] = "C"
    with pytest.raises(V2FeatureError, match="conflicting wild-type"):
        build_feature_matrices(invalid)


def test_numeric_features_use_pool_median_imputation_and_report_it() -> None:
    pool = _pool()
    pool.loc[0, "esm_wt_logp"] = np.nan
    pool.loc[:, "d_charge"] = np.nan
    expected_values = pool["esm_wt_logp"].to_numpy(dtype=float)
    expected_median = float(np.median(expected_values[np.isfinite(expected_values)]))
    design = build_feature_matrices(pool, track="L")
    column = design.feature_names.index("esm_wt_logp")
    filled = np.where(np.isnan(expected_values), expected_median, expected_values)
    expected_mean = float(np.mean(filled))
    expected_scale = float(np.std(filled))
    assert design.imputed_counts["esm_wt_logp"] == 1
    assert design.imputed_counts["d_charge"] == len(pool)
    assert "d_charge" in design.all_nan_columns
    assert np.allclose(design.X[:, column], (filled - expected_mean) / expected_scale)
    assert np.allclose(design.X[:, design.feature_names.index("d_charge")], 0.0)


def test_position_reparameterization_has_the_registered_prior_covariance() -> None:
    positions = np.asarray([1, 1, 3, 5, 5], dtype=np.int64)
    design = build_position_design(positions, ell=2)
    expected = np.exp(-np.abs(np.subtract.outer(design.positions, design.positions)) / 2.0)
    assert np.allclose(design.cholesky @ design.cholesky.T, expected + 1e-8 * np.eye(len(expected)))
    indices = np.asarray([0, 0, 1, 2, 2])
    row_covariance = expected[np.ix_(indices, indices)]
    row_covariance += 1e-8 * (positions[:, None] == positions[None, :])
    assert np.allclose(design.matrix @ design.matrix.T, row_covariance)


def test_ell_zero_is_iid_and_large_ell_remains_finite(caplog) -> None:
    caplog.set_level(logging.INFO, logger="xynapse.loop.v2.features_v2")
    positions = np.asarray([2, 4, 9], dtype=np.int64)
    iid = build_position_design(positions, ell=0)
    assert np.allclose(iid.covariance, np.eye(3))
    assert np.allclose(iid.matrix @ iid.matrix.T, np.eye(3) * (1.0 + 1e-8))
    smooth = build_position_design(positions, ell=10000)
    assert np.isfinite(smooth.matrix).all()
    assert any("position covariance Cholesky used jitter" in record.message for record in caplog.records)
    with pytest.raises(V2FeatureError, match="non-negative integer"):
        build_position_design(positions, ell=-1)
    with pytest.raises(V2FeatureError, match="positive integers"):
        build_position_design(np.asarray([1.0, 2.0]), ell=1)
