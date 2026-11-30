from __future__ import annotations

import pytest

from xynapse.loop.oracle import OracleError, SealedOracle


def test_oracle_exposes_only_sorted_keys_and_explicit_query_results() -> None:
    labels = {
        ("PTEST", 2, "A", "C"): 2.0,
        ("PTEST", 1, "A", "C"): 1.0,
    }
    oracle = SealedOracle(labels)
    assert oracle.pool_keys == (("PTEST", 1, "A", "C"), ("PTEST", 2, "A", "C"))
    assert oracle.query([("PTEST", 2, "A", "C")]) == [2.0]
    with pytest.raises(AttributeError, match="does not expose"):
        _ = oracle.labels
    with pytest.raises(AttributeError, match="does not expose"):
        _ = oracle._SealedOracle__labels
    with pytest.raises(AttributeError, match="does not expose"):
        _ = oracle._SealedOracle__pool_keys


def test_oracle_validates_labels_and_rejects_unqueried_unknown_keys() -> None:
    with pytest.raises(OracleError, match="non-empty mutation-key mapping"):
        SealedOracle({})
    with pytest.raises(OracleError, match="must be finite"):
        SealedOracle({("PTEST", 1, "A", "C"): float("nan")})
    oracle = SealedOracle({("PTEST", 1, "A", "C"): 1.0})
    with pytest.raises(OracleError, match="not in the oracle pool"):
        oracle.query([("PTEST", 2, "A", "C")])
