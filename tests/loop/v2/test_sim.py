from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from xynapse.loop.oracle import SealedOracle
from xynapse.loop.v2.acquire import propose_v2_batch
from xynapse.loop.v2.features_v2 import build_feature_matrices
from xynapse.loop.v2.sim import V2Assay, V2SimulationError, simulate_v2_episode


def _assay(fixture, pool=None) -> V2Assay:
    return V2Assay(
        assay_id="assay-test",
        target="stability",
        protein_id="PTEST",
        cluster_id="cluster-test",
        objective="maximize",
        candidate_pool=pool if pool is not None else fixture["pool"],
        track="L",
        data_origin="TEST_FIXTURE",
    )


def test_v2_episode_is_sealed_provenance_tagged_and_records_round_diagnostics(v2_fixture) -> None:
    reliability = []
    result = simulate_v2_episode(
        _assay(v2_fixture),
        "v2_full",
        v2_fixture["prior"],
        v2_fixture["config"],
        seed=11,
        evaluation_labels=v2_fixture["labels"],
        reliability_sink=reliability,
    )
    assert result["data_origin"] == "TEST_FIXTURE"
    assert result["dataset_ids"] == ["TEST_FIXTURE:assay-test"]
    assert result["dataset_checksums"]["test_fixture"]
    assert result["exclusion_set_hashes"]["proteins_sha256"] == "1" * 64
    assert result["metrics"]["n_queried"] == 12
    assert len(result["rounds"]) == 3
    assert len(reliability) == 3
    assert all(len(row["batch_keys"]) == 4 for row in result["rounds"])
    assert all(row["orientation_convention"].startswith("positive means assay values increase") for row in result["rounds"])
    flattened = [tuple(key) for row in result["rounds"] for key in row["batch_keys"]]
    assert len(flattened) == len(set(flattened))
    with pytest.raises(AttributeError, match="does not expose"):
        SealedOracle(v2_fixture["labels"]).labels


def test_v2_episode_proposals_are_row_order_invariant(v2_fixture) -> None:
    original = simulate_v2_episode(
        _assay(v2_fixture),
        "v2_full",
        v2_fixture["prior"],
        v2_fixture["config"],
        seed=27,
        evaluation_labels=v2_fixture["labels"],
    )
    reversed_pool = v2_fixture["pool"].iloc[::-1].reset_index(drop=True)
    reordered = simulate_v2_episode(
        _assay(v2_fixture, reversed_pool),
        "v2_full",
        v2_fixture["prior"],
        v2_fixture["config"],
        seed=27,
        evaluation_labels=v2_fixture["labels"],
    )
    assert [row["batch_keys"] for row in original["rounds"]] == [row["batch_keys"] for row in reordered["rounds"]]
    assert original["metrics"]["EF@B"] == reordered["metrics"]["EF@B"]


def test_unqueried_label_permutation_cannot_change_the_next_proposed_batch(v2_fixture) -> None:
    pool = v2_fixture["pool"]
    features = v2_fixture["features"]
    prior = v2_fixture["prior"]
    labels = v2_fixture["labels"]
    config = v2_fixture["config"]
    first = propose_v2_batch(
        "v2_full", pool, features, prior, (), (), "maximize", 4, config,
        assay_id="assay-test", condition="as_is", seed=4, round_index=0,
    ).records
    first_keys = tuple(
        (row.protein_id, int(row.position), row.wt, row.mut)
        for row in first.itertuples(index=False)
    )
    remaining = [key for key in features.row_keys if key not in set(first_keys)]
    permuted_labels = dict(labels)
    permuted_values = [labels[key] for key in remaining][::-1]
    for key, value in zip(remaining, permuted_values, strict=True):
        permuted_labels[key] = value
    oracle_a = SealedOracle(labels)
    oracle_b = SealedOracle(permuted_labels)
    observed_a = oracle_a.query(first_keys)
    observed_b = oracle_b.query(first_keys)
    assert observed_a == observed_b

    second_a = propose_v2_batch(
        "v2_full", pool, features, prior, first_keys, observed_a, "maximize", 4, config,
        assay_id="assay-test", condition="as_is", seed=4, round_index=1,
    ).records
    second_b = propose_v2_batch(
        "v2_full", pool, features, prior, first_keys, observed_b, "maximize", 4, config,
        assay_id="assay-test", condition="as_is", seed=4, round_index=1,
    ).records
    assert permuted_labels != labels
    assert second_a["key"].tolist() == second_b["key"].tolist()


def test_runtime_r15_assertion_rejects_protein_and_cluster_prior_membership(v2_fixture) -> None:
    labels = v2_fixture["labels"]
    bad_protein = replace(v2_fixture["prior"], training_protein_ids=("PTEST",))
    with pytest.raises(V2SimulationError, match="R15 violation.*protein"):
        simulate_v2_episode(
            _assay(v2_fixture), "v2_full", bad_protein, v2_fixture["config"],
            seed=1, evaluation_labels=labels,
        )
    bad_cluster = replace(v2_fixture["prior"], training_cluster_ids=("cluster-test",))
    with pytest.raises(V2SimulationError, match="R15 violation.*cluster"):
        simulate_v2_episode(
            _assay(v2_fixture), "v2_full", bad_cluster, v2_fixture["config"],
            seed=1, evaluation_labels=labels,
        )


def test_v1_strategies_and_registered_baselines_share_the_episode_interface(v2_fixture) -> None:
    v1 = simulate_v2_episode(
        _assay(v2_fixture),
        "v1_greedy",
        v2_fixture["prior"],
        v2_fixture["config"],
        seed=9,
        evaluation_labels=v2_fixture["labels"],
    )
    assert v1["strategy"] == "v1_greedy"
    assert v1["metrics"]["n_queried"] == 12
    for strategy in ("v1_full", "zeroshot_esm_oracle_sign", "zeroshot_esm_naive_sign"):
        baseline = simulate_v2_episode(
            _assay(v2_fixture), strategy, v2_fixture["prior"], v2_fixture["config"],
            seed=9, evaluation_labels=v2_fixture["labels"],
        )
        assert baseline["strategy"] == strategy
        assert baseline["metrics"]["n_queried"] == 12

    random = simulate_v2_episode(
        _assay(v2_fixture),
        "random",
        v2_fixture["prior"],
        v2_fixture["config"],
        seed=9,
        evaluation_labels=v2_fixture["labels"],
    )
    assert random["strategy"] == "random"
    assert random["metrics"]["n_queried"] == 12
