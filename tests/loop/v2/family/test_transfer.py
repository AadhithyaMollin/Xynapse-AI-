from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from xynapse.loop.v2.family.align import align_sequences
from xynapse.loop.v2.family.transfer import (
    TRANSFER_FEATURE_NAMES,
    TransferFeatureError,
    build_transfer_features,
)


def _pools(
    source_sequence: str = "ACDE",
    target_sequence: str = "ACDE",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, int, str, str], float]]:
    amino_acids = "FGHIKLMN"
    source_rows: list[dict[str, object]] = []
    target_rows: list[dict[str, object]] = []
    labels: dict[tuple[str, int, str, str], float] = {}
    row_index = 0
    for position, source_wt in enumerate(source_sequence, start=1):
        for mutant in amino_acids[:2]:
            if mutant == source_wt:
                continue
            key = ("SOURCE", position, source_wt, mutant)
            esm = float(row_index + 1)
            source_rows.append({
                "protein_id": key[0], "position": position, "wt": source_wt,
                "mut": mutant, "esm_llr": esm,
            })
            labels[key] = -esm
            row_index += 1
    for position, target_wt in enumerate(target_sequence, start=1):
        for mutant in amino_acids[:2]:
            if mutant == target_wt:
                continue
            target_rows.append({
                "protein_id": "TARGET", "position": position,
                "wt": target_wt, "mut": mutant,
            })
    return pd.DataFrame(source_rows), pd.DataFrame(target_rows), labels


def _build(
    source_pool: pd.DataFrame,
    target_pool: pd.DataFrame,
    labels: dict[tuple[str, int, str, str], float],
    source_sequence: str = "ACDE",
    target_sequence: str = "ACDE",
    **kwargs: object,
):
    return build_transfer_features(
        source_pool,
        labels,
        target_pool,
        source_sequence=source_sequence,
        target_sequence=target_sequence,
        alignment=align_sequences(source_sequence, target_sequence, window=3),
        source_cluster_id="source-cluster",
        target_cluster_id="target-cluster",
        window=3,
        **kwargs,
    )


def test_transfer_orientation_exact_substitution_and_position_shrinkage() -> None:
    source, target, labels = _pools()
    features = _build(source, target, labels)
    assert features.orientation_sign == -1
    assert features.feature_names == TRANSFER_FEATURE_NAMES
    assert features.matrix.shape == (len(target), len(TRANSFER_FEATURE_NAMES))
    position = 2
    mutant = str(target.iloc[2]["mut"])
    row_index = next(
        index for index, key in enumerate(features.row_keys)
        if key[1] == position and key[3] == mutant
    )
    source_match = next(
        key for key in labels if key[1] == position and key[3] == mutant
    )
    raw = np.asarray([labels[key] for key in sorted(labels)])
    mean, scale = float(raw.mean()), float(raw.std())
    oriented = -(labels[source_match] - mean) / scale
    assert features.matrix[row_index, 0] == pytest.approx(oriented)
    assert features.matrix[row_index, 1] == 1.0
    position_keys = [key for key in labels if key[1] == position]
    pos_mean = np.mean([-(labels[key] - mean) / scale for key in position_keys])
    assert features.matrix[row_index, 2] == pytest.approx((2 / 5) * pos_mean)
    assert features.matrix[row_index, 3] == pytest.approx(np.log1p(2))
    assert features.matrix[row_index, 4] == 1.0
    assert features.sha256 == _build(source, target, labels).sha256


def test_missing_exact_substitution_has_zero_same_and_observation_flag() -> None:
    source, target, labels = _pools()
    target.loc[target.index[0::2], "mut"] = "W"
    target.loc[target.index[1::2], "mut"] = "Y"
    result = _build(source, target, labels)
    assert np.all(result.matrix[:, 0] == 0.0)
    assert np.all(result.matrix[:, 1] == 0.0)
    assert np.all(result.matrix[:, 6] == 1.0)


def test_identity_gate_zeros_all_features_except_inactive_flag() -> None:
    source, target, labels = _pools("ACDE", "AAAA")
    result = _build(
        source, target, labels, "ACDE", "AAAA", min_window_identity=1.0
    )
    inactive = result.matrix[:, 6] == 0.0
    assert inactive.any()
    assert np.all(result.matrix[inactive, :6] == 0.0)
    assert result.active_fraction < 1.0


def test_target_only_columns_cannot_leak_into_transfer_features() -> None:
    source, target, labels = _pools()
    baseline = _build(source, target, labels)
    target["target_label"] = np.arange(len(target), dtype=float)
    target["target_label"] = target["target_label"].sample(frac=1, random_state=17).to_numpy()
    changed = _build(source, target, labels)
    np.testing.assert_array_equal(baseline.matrix, changed.matrix)
    assert "target_labels" not in inspect.signature(build_transfer_features).parameters


def test_source_label_permutation_changes_features() -> None:
    source, target, labels = _pools()
    baseline = _build(source, target, labels)
    values = np.asarray(list(labels.values()))
    permuted_values = np.roll(values, 2)
    permuted = dict(zip(labels, permuted_values, strict=True))
    changed = _build(source, target, permuted)
    assert not np.array_equal(baseline.matrix, changed.matrix)


def test_same_protein_or_cluster_is_rejected() -> None:
    source, target, labels = _pools()
    with pytest.raises(TransferFeatureError, match="protein ids must differ"):
        build_transfer_features(
            source, labels, source, source_sequence="ACDE", target_sequence="ACDE",
            alignment=align_sequences("ACDE", "ACDE", window=3),
            source_cluster_id="c1", target_cluster_id="c2", window=3,
        )
    with pytest.raises(TransferFeatureError, match="cluster ids must differ"):
        build_transfer_features(
            source, labels, target, source_sequence="ACDE", target_sequence="ACDE",
            alignment=align_sequences("ACDE", "ACDE", window=3),
            source_cluster_id="same", target_cluster_id="same", window=3,
        )


def test_incomplete_source_labels_and_wt_mismatch_fail_loudly() -> None:
    source, target, labels = _pools()
    incomplete = dict(labels)
    incomplete.pop(next(iter(incomplete)))
    with pytest.raises(TransferFeatureError, match="exactly cover"):
        _build(source, target, incomplete)
    with pytest.raises(TransferFeatureError, match="target pool WT mismatch"):
        _build(source, target, labels, target_sequence="GCDE")
