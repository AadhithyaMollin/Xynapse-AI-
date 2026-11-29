from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import spearmanr

from xynapse.loop.synthetic import SyntheticDataError, make_synthetic_assay


def test_synthetic_generator_is_deterministic_and_complete() -> None:
    first = make_synthetic_assay(22, sequence_length=7, assay_id="SYNTH-TEST", target="stability")
    second = make_synthetic_assay(22, sequence_length=7, assay_id="SYNTH-TEST", target="stability")
    assert first.data_origin == "SYNTHETIC"
    assert len(first.candidate_pool) == 19 * 7
    assert first.candidate_pool.equals(second.candidate_pool)
    np.testing.assert_array_equal(first.feature_matrix, second.feature_matrix)
    np.testing.assert_array_equal(first.anchor_values, second.anchor_values)
    assert first.labels == second.labels
    assert first.feature_matrix.shape[0] == len(first.labels)
    assert len(first.feature_names) == first.feature_matrix.shape[1]


def test_synthetic_generator_supports_inverted_and_function_assays() -> None:
    assay = make_synthetic_assay(76, sequence_length=12, target="function", inverted=True)
    values = np.asarray([assay.labels[tuple(key)] for key in assay.candidate_pool.itertuples(index=False, name=None)])
    rho = float(spearmanr(values, assay.anchor_values).statistic)
    assert assay.true_direction_sign == -1
    assert rho < -0.7
    assert np.isfinite(assay.feature_matrix).all()
    assert np.isfinite(values).all()


def test_generator_rejects_invalid_seed_length_and_target() -> None:
    with pytest.raises(SyntheticDataError, match="seed must be a non-negative integer"):
        make_synthetic_assay(-1)
    with pytest.raises(SyntheticDataError, match="sequence_length must be an integer"):
        make_synthetic_assay(1, sequence_length=1)
    with pytest.raises(SyntheticDataError, match="target must be one of"):
        make_synthetic_assay(1, target="other")
