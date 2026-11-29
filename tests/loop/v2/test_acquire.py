from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from xynapse.loop.v2.acquire import derive_rng, propose_v2_batch
from xynapse.loop.v2.features_v2 import build_feature_matrices


def _propose(
    fixture: dict[str, object],
    *,
    strategy: str = "v2_full",
    pool: pd.DataFrame | None = None,
    features=None,
    labeled_keys=(),
    labeled_values=(),
    objective: str = "maximize",
    k: int = 4,
    seed: int = 3,
    config=None,
):
    return propose_v2_batch(
        strategy,
        pool if pool is not None else fixture["pool"],
        features if features is not None else fixture["features"],
        fixture["prior"],
        labeled_keys,
        labeled_values,
        objective,
        k,
        config if config is not None else fixture["config"],
        assay_id="assay-test",
        condition="as_is",
        seed=seed,
        round_index=0,
    )


def test_parallel_thompson_is_deterministic_row_order_invariant_and_unique(v2_fixture) -> None:
    pool = v2_fixture["pool"]
    features = v2_fixture["features"]
    labels = v2_fixture["labels"]
    labeled = features.row_keys[:3]
    observed = [labels[key] for key in labeled]
    first = _propose(v2_fixture, labeled_keys=labeled, labeled_values=observed, seed=19).records
    repeated = _propose(v2_fixture, labeled_keys=labeled, labeled_values=observed, seed=19).records
    assert first.equals(repeated)
    assert len(first) == 4
    chosen = [tuple(row) for row in first[["protein_id", "position", "wt", "mut"]].itertuples(index=False, name=None)]
    assert len(set(chosen)) == len(chosen)
    assert not set(chosen).intersection(labeled)
    assert set(chosen).issubset(set(features.row_keys))

    reversed_pool = pool.iloc[::-1].reset_index(drop=True)
    reversed_features = build_feature_matrices(reversed_pool, track="L")
    reordered = _propose(
        v2_fixture,
        pool=reversed_pool,
        features=reversed_features,
        labeled_keys=labeled,
        labeled_values=observed,
        seed=19,
    ).records
    assert first["key"].tolist() == reordered["key"].tolist()


def test_position_cap_batch_size_and_remaining_pool_contract(v2_fixture) -> None:
    pool = v2_fixture["pool"]
    features = v2_fixture["features"]
    labels = v2_fixture["labels"]
    config = deepcopy(v2_fixture["config"])
    config["strategy_defaults"]["position_cap"] = 3
    labeled = (features.row_keys[0],)
    selected = _propose(
        v2_fixture,
        labeled_keys=labeled,
        labeled_values=(labels[labeled[0]],),
        k=8,
        config=config,
    ).records
    counts = pd.Series([key[1] for key in labeled] + selected["position"].tolist()).value_counts()
    assert len(selected) == 8
    assert int(counts.max()) <= 3

    nearly_full = features.row_keys[:-2]
    remaining = _propose(
        v2_fixture,
        labeled_keys=nearly_full,
        labeled_values=[labels[key] for key in nearly_full],
        k=12,
    ).records
    assert len(remaining) == 2
    all_labeled = features.row_keys
    none = _propose(
        v2_fixture,
        labeled_keys=all_labeled,
        labeled_values=[labels[key] for key in all_labeled],
        k=1,
    ).records
    assert none.empty


def test_single_position_pool_and_k_one_are_supported(v2_fixture) -> None:
    pool = v2_fixture["pool"].loc[lambda frame: frame["position"].eq(1)].reset_index(drop=True)
    features = build_feature_matrices(pool, track="L")
    proposal = _propose(v2_fixture, pool=pool, features=features, k=1).records
    assert len(proposal) == 1
    assert set(proposal["position"]) == {1}


def test_ablation_strategies_keep_their_registered_contracts(v2_fixture) -> None:
    features = v2_fixture["features"]
    labels = v2_fixture["labels"]
    labeled = features.row_keys[:5]
    values = [labels[key] for key in labeled]
    no_position = _propose(v2_fixture, strategy="v2_no_position", labeled_keys=labeled, labeled_values=values)
    assert no_position.posterior.position_count == 0
    no_meta = _propose(v2_fixture, strategy="v2_no_meta", labeled_keys=labeled, labeled_values=values)
    assert np.array_equal(no_meta.posterior.prior_weights, np.asarray([0.5, 0.5]))
    no_mixture = _propose(v2_fixture, strategy="v2_no_mixture", labeled_keys=labeled, labeled_values=values)
    assert set(no_mixture.records["component"]) == {0}
    ucb = _propose(v2_fixture, strategy="v2_ucb", labeled_keys=labeled, labeled_values=values)
    assert set(ucb.records["reason"]) == {"mixture_ucb"}


def test_objective_symmetry_for_mixture_mean_ucb(v2_fixture) -> None:
    features = v2_fixture["features"]
    labels = v2_fixture["labels"]
    labeled = features.row_keys[:10]
    positive = [labels[key] for key in labeled]
    positive_batch = _propose(
        v2_fixture,
        strategy="v2_ucb",
        labeled_keys=labeled,
        labeled_values=positive,
        objective="maximize",
        k=5,
    ).records
    negative_batch = _propose(
        v2_fixture,
        strategy="v2_ucb",
        labeled_keys=labeled,
        labeled_values=[-value for value in positive],
        objective="minimize",
        k=5,
    ).records
    assert positive_batch["key"].tolist() == negative_batch["key"].tolist()


def test_independent_per_slot_streams_and_prior_mixture_proportions(v2_fixture) -> None:
    values = []
    for seed in range(1000):
        first = derive_rng(
            assay_id="assay-test", condition="as_is", strategy="v2_full",
            seed=seed, round_index=0, draw_index=0,
        ).standard_normal()
        second = derive_rng(
            assay_id="assay-test", condition="as_is", strategy="v2_full",
            seed=seed, round_index=0, draw_index=1,
        ).standard_normal()
        assert first != second
        values.append(first)
    assert len(set(values)) == len(values)

    config = deepcopy(v2_fixture["config"])
    config["strategy_defaults"]["ts_scale"] = 1e-12
    features = v2_fixture["features"]
    high = max(features.row_keys, key=lambda key: features.X[features.row_keys.index(key), 0])
    low = min(features.row_keys, key=lambda key: features.X[features.row_keys.index(key), 0])
    high_count = 0
    seeds = 240
    for seed in range(seeds):
        proposal = _propose(v2_fixture, k=1, seed=seed, config=config).records
        selected = tuple(proposal.loc[0, ["protein_id", "position", "wt", "mut"]])
        assert selected in {high, low}
        high_count += int(selected == high)
    result = binomtest(high_count, seeds, 0.5)
    assert result.pvalue > 0.01
    assert 0.4 < high_count / seeds < 0.6


def test_ts_scale_to_zero_selects_the_known_prior_optimum(v2_fixture) -> None:
    config = deepcopy(v2_fixture["config"])
    config["strategy_defaults"]["ts_scale"] = 1e-12
    expected = max(v2_fixture["features"].row_keys, key=lambda key: v2_fixture["features"].X[v2_fixture["features"].row_keys.index(key), 0])
    successes = 0
    for seed in range(30):
        proposal = _propose(v2_fixture, strategy="v2_no_mixture", k=1, seed=seed, config=config).records
        chosen = tuple(proposal.loc[0, ["protein_id", "position", "wt", "mut"]])
        successes += int(chosen == expected)
    assert successes == 30
