from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from xynapse.loop.columns import MUTATION_KEY_COLUMNS, TIER1_FEATURE_COLUMNS
from xynapse.loop.features import FeaturePreparationError, FeatureTransformer
from xynapse.loop.schema import CANONICAL_AA


def _pool() -> pd.DataFrame:
    rows = []
    for position, wt in enumerate(("A", "C", "D"), start=1):
        for mut in CANONICAL_AA:
            if mut != wt:
                rows.append(("PTEST", position, wt, mut))
    frame = pd.DataFrame(rows, columns=MUTATION_KEY_COLUMNS)
    index = np.arange(len(frame), dtype=float)
    frame["ddg_pred"] = np.sin(index / 5)
    frame["p_impact"] = np.linspace(0.0, 1.0, len(frame))
    for feature_index, column in enumerate(TIER1_FEATURE_COLUMNS):
        if column in MUTATION_KEY_COLUMNS:
            continue
        frame[column] = index * (feature_index + 1) / 10.0
    frame["esm_llr"] = np.cos(index / 3)
    return frame


def test_feature_design_splits_anchors_and_reports_pool_median_imputation() -> None:
    pool = _pool()
    pool.loc[0, "esm_llr"] = np.nan
    pool["esm_pos_min_llr"] = np.nan
    transformer = FeatureTransformer("stability")
    design = transformer.fit_transform(pool)
    assert design.anchor_indices == (0, 1, 2)
    assert len(design.residual_indices) == design.matrix.shape[1] - 3
    assert design.imputed_counts["esm_llr"] == 1
    assert "esm_pos_min_llr" in design.all_nan_columns
    assert np.isfinite(design.matrix).all()
    assert design.matrix.shape == (len(pool), len(design.feature_names))
    assert design.feature_names[:3] == ("ddg_pred", "logit_p_impact", "esm_llr")
    median = float(np.median(pool["esm_llr"].dropna().to_numpy(dtype=float)))
    expected_imputed = (median - transformer.mean_[2]) / transformer.scale_[2]
    assert design.matrix[0, 2] == pytest.approx(expected_imputed)
    assert transformer.metadata()["fit_imputed_counts"]["esm_llr"] == 1


def test_transformer_uses_clipped_probability_logit_and_function_anchor() -> None:
    pool = _pool()
    design = FeatureTransformer("function").fit_transform(pool)
    assert design.feature_names[0:3] == ("ddg_pred", "logit_p_impact", "esm_llr")
    assert design.anchor_indices == (0, 1, 2)
    assert np.isfinite(design.matrix).all()
    assert np.all(np.abs(design.matrix[:, 1]) < 10.0)


def test_pool_row_order_does_not_change_fitted_statistics_or_key_aligned_features() -> None:
    pool = _pool()
    shuffled = pool.sample(frac=1.0, random_state=37).reset_index(drop=True)
    first = FeatureTransformer("stability").fit(pool)
    second = FeatureTransformer("stability").fit(shuffled)
    np.testing.assert_array_equal(first.mean_, second.mean_)
    np.testing.assert_array_equal(first.scale_, second.scale_)
    left = first.transform(pool)
    right = second.transform(shuffled)
    left_by_key = {tuple(key): row for key, row in zip(pool.loc[:, list(MUTATION_KEY_COLUMNS)].itertuples(index=False, name=None), left.matrix)}
    right_by_key = {tuple(key): row for key, row in zip(shuffled.loc[:, list(MUTATION_KEY_COLUMNS)].itertuples(index=False, name=None), right.matrix)}
    assert left_by_key.keys() == right_by_key.keys()
    for key in left_by_key:
        np.testing.assert_array_equal(left_by_key[key], right_by_key[key])


def test_constant_columns_are_scaled_safely_and_nonfinite_infinity_is_rejected() -> None:
    pool = _pool()
    pool["d_charge"] = 0.0
    transformer = FeatureTransformer("stability").fit(pool)
    design = transformer.transform(pool)
    assert "d_charge" in design.constant_columns
    assert np.all(design.matrix[:, design.feature_names.index("d_charge")] == 0.0)

    pool.loc[2, "blosum62"] = np.inf
    with pytest.raises(FeaturePreparationError, match="row 2, column 'blosum62' contains infinity"):
        FeatureTransformer("stability").fit(pool)


def test_feature_transformer_rejects_bad_pool_and_requires_fit_before_transform() -> None:
    with pytest.raises(FeaturePreparationError, match="candidate pool is empty"):
        FeatureTransformer("stability").fit(pd.DataFrame())
    with pytest.raises(FeaturePreparationError, match="target must be one of"):
        FeatureTransformer("other")
    with pytest.raises(FeaturePreparationError, match="must be fitted"):
        FeatureTransformer("stability").transform(_pool())
    pool = _pool()
    pool.loc[0, "wt"] = "B"
    with pytest.raises(FeaturePreparationError, match="non-canonical residues"):
        FeatureTransformer("stability").fit(pool)
