from __future__ import annotations

import numpy as np
import pytest

from xynapse.loop.direction import DirectionInferenceError, infer_direction


def test_positive_and_inverted_assay_relations_resolve_deterministically() -> None:
    rng = np.random.default_rng(211)
    anchor = np.linspace(-2.0, 2.0, 48)
    positive = anchor + rng.normal(scale=0.15, size=anchor.size)
    negative = -anchor + rng.normal(scale=0.15, size=anchor.size)
    result = infer_direction(positive, anchor, B=1200, seed=92)
    inverted = infer_direction(negative, anchor, B=1200, seed=92)
    assert result.state == "resolved_positive"
    assert result.rho is not None and result.rho > 0.9
    assert result.ci_low is not None and result.ci_low > 0.0
    assert inverted.state == "resolved_negative"
    assert inverted.rho is not None and inverted.rho < -0.9
    assert inverted.ci_high is not None and inverted.ci_high < 0.0
    assert result == infer_direction(positive, anchor, B=1200, seed=92)


def test_insufficient_data_state_is_not_overridden_by_a_perfect_correlation() -> None:
    result = infer_direction(np.arange(7.0), np.arange(7.0), B=100, seed=3, min_labels_for_direction=8)
    assert result.state == "insufficient_data"
    assert result.rho == pytest.approx(1.0)
    assert result.n_labels == 7


def test_null_relation_is_ambiguous_in_at_least_ninety_percent_of_trials() -> None:
    resolved = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        y = rng.normal(size=32)
        anchor = rng.normal(size=32)
        result = infer_direction(y, anchor, B=300, seed=seed, min_labels_for_direction=8)
        resolved += result.state.startswith("resolved_")
    assert resolved <= 10


def test_constant_and_too_short_inputs_have_explicit_undefined_statistics() -> None:
    constant = infer_direction(np.ones(10), np.arange(10.0), B=100, seed=1)
    assert constant.state == "ambiguous"
    assert constant.rho is None
    assert constant.confidence_interval is None

    one = infer_direction(np.array([1.0]), np.array([4.0]), B=10, seed=1)
    assert one.state == "insufficient_data"
    assert one.rho is None
    assert one.confidence_interval is None


def test_direction_input_validation_is_typed_and_actionable() -> None:
    with pytest.raises(DirectionInferenceError, match="lengths differ"):
        infer_direction(np.arange(3), np.arange(2))
    with pytest.raises(DirectionInferenceError, match="assay value at row 1 is not finite"):
        infer_direction(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    with pytest.raises(DirectionInferenceError, match="anchor value at row 0 is not finite"):
        infer_direction(np.array([1.0, 2.0]), np.array([np.inf, 2.0]))
    with pytest.raises(DirectionInferenceError, match="B must be a positive integer"):
        infer_direction(np.arange(3), np.arange(3), B=0)
    with pytest.raises(DirectionInferenceError, match="seed must be a non-negative integer"):
        infer_direction(np.arange(3), np.arange(3), seed=-1)
