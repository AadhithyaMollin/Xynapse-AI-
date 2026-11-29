from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from xynapse.loop.acquire import AcquisitionError, STRATEGY_REGISTRY, propose_batch, propose_strategy
from xynapse.loop.model import GroupedBayesianLinear
from xynapse.loop.schema import CANONICAL_AA


def _pool(*, positions: int = 3, mutations_per_position: int = 3) -> pd.DataFrame:
    rows = []
    wild_types = CANONICAL_AA[:positions]
    for position, wt in enumerate(wild_types, start=1):
        mutants = [aa for aa in CANONICAL_AA if aa != wt][:mutations_per_position]
        for mut in mutants:
            rows.append(("PTEST", position, wt, mut))
    frame = pd.DataFrame(rows, columns=("protein_id", "position", "wt", "mut"))
    index = np.arange(len(frame), dtype=float)
    frame["ddg_pred"] = index / max(1, len(frame) - 1)
    frame["resid_a"] = np.sin(index * 0.73)
    frame["resid_b"] = np.cos(index * 0.41)
    return frame


def _design(pool: pd.DataFrame) -> np.ndarray:
    return pool[["ddg_pred", "resid_a", "resid_b"]].to_numpy(dtype=float)


def _model(pool: pd.DataFrame, *, y: np.ndarray | None = None, anchors=(0,), residuals=(1, 2)) -> GroupedBayesianLinear:
    x = _design(pool)
    labels = y if y is not None else 0.8 * x[:5, 0] + 0.15 * x[:5, 1]
    return GroupedBayesianLinear(
        tau_A=0.01, tau_R=10.0, sigma2=0.2, min_labels_for_evidence_fit=50, optimize_evidence=False,
    ).fit(x[:len(labels)], labels, anchor_indices=anchors, residual_indices=residuals)


def _config(*, explore: float = 0.4, cap: int = 10, beta: float = 1.0) -> dict:
    return {"ucb_beta": beta, "explore_frac": explore, "max_per_position": cap}


def test_labeled_candidate_is_never_returned_even_when_it_has_the_best_score() -> None:
    pool = _pool(positions=1, mutations_per_position=3)
    candidate_x = pool[["ddg_pred"]].to_numpy(dtype=float)
    model = GroupedBayesianLinear(
        tau_A=0.01, tau_R=10.0, sigma2=0.01, min_labels_for_evidence_fit=10, optimize_evidence=False,
    ).fit(candidate_x, 3.0 * candidate_x[:, 0], anchor_indices=(0,), residual_indices=())
    labeled_key = tuple(pool.iloc[-1][["protein_id", "position", "wt", "mut"]])

    batch = propose_batch(
        pool, [labeled_key], model, "maximize", 1, _config(explore=0.0, cap=10, beta=0.0), 6,
        feature_matrix=candidate_x, residual_indices=(),
    )

    assert len(batch) == 1
    assert tuple(batch.iloc[0][["protein_id", "position", "wt", "mut"]]) != labeled_key


def test_batch_size_excludes_labeled_duplicates_and_respects_position_cap() -> None:
    pool = _pool(positions=4, mutations_per_position=4)
    model = _model(pool)
    labeled = [tuple(pool.iloc[0][["protein_id", "position", "wt", "mut"]])]
    batch = propose_batch(pool, labeled, model, "maximize", 4, _config(explore=0.5, cap=1), 17)
    assert len(batch) == 4
    assert batch["key"].is_unique
    assert not set(batch["key"]) & {f"{pool.iloc[0].wt}{pool.iloc[0].position}{pool.iloc[0].mut}"}
    assert batch["protein_id"].eq("PTEST").all()
    assert batch.groupby("position").size().max() <= 1
    assert set(batch["reason"]) == {"exploit", "explore"}


def test_requested_exploration_count_and_output_reason_labels_are_exact() -> None:
    pool = _pool(positions=6, mutations_per_position=3)
    model = _model(pool)
    batch = propose_batch(pool, [], model, "maximize", 5, _config(explore=0.4), 3)
    assert len(batch) == 5
    assert (batch["reason"] == "explore").sum() == math.ceil(0.4 * 5)
    assert (batch["reason"] == "exploit").sum() == 5 - math.ceil(0.4 * 5)


def test_pool_order_invariance_and_same_seed_determinism() -> None:
    pool = _pool(positions=5, mutations_per_position=4)
    model = _model(pool)
    first = propose_batch(pool, [], model, "maximize", 6, _config(explore=0.5), 88)
    shuffled_pool = pool.sample(frac=1.0, random_state=19).reset_index(drop=True)
    second = propose_batch(shuffled_pool, [], model, "maximize", 6, _config(explore=0.5), 88)
    assert first.equals(second)


def test_maximize_and_negated_minimize_have_objective_symmetry() -> None:
    pool = _pool(positions=5, mutations_per_position=4)
    x = _design(pool)
    y = 2.0 + 3.0 * x[:, 0] + 0.05 * x[:, 1]
    model_max = _model(pool, y=y[:12])
    model_min_negated = _model(pool, y=-y[:12])
    config = _config(explore=0.0, beta=0.0)
    maximize = propose_batch(pool, [], model_max, "maximize", 5, config, 12)
    minimize_negated = propose_batch(pool, [], model_min_negated, "minimize", 5, config, 12)
    assert set(maximize["key"]) == set(minimize_negated["key"])


def test_explore_selection_scores_use_epistemic_std_and_updates_covariance() -> None:
    pool = pd.DataFrame({
        "protein_id": ["PVAR"] * 3,
        "position": [1, 2, 3],
        "wt": ["A"] * 3,
        "mut": ["C"] * 3,
    })
    candidate_x = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    model = GroupedBayesianLinear(
        tau_A=1.0, tau_R=1.0, sigma2=1.0, min_labels_for_evidence_fit=10, optimize_evidence=False,
    ).fit(np.zeros((1, 2)), np.zeros(1), anchor_indices=(0, 1), residual_indices=())

    batch = propose_batch(
        pool, [], model, "maximize", 2, _config(explore=1.0, cap=10), 5,
        feature_matrix=candidate_x, residual_indices=(),
    )

    assert batch["position"].tolist() == [1, 3]
    np.testing.assert_allclose(batch["score"].to_numpy(), batch["epistemic_std"].to_numpy())


def test_equal_scores_use_stable_mutation_key_across_pool_permutations() -> None:
    pool = pd.DataFrame({
        "protein_id": ["PTIE"] * 4,
        "position": [4, 1, 3, 2],
        "wt": ["A"] * 4,
        "mut": ["C"] * 4,
    })
    model = GroupedBayesianLinear(
        tau_A=1.0, tau_R=1.0, sigma2=1.0, min_labels_for_evidence_fit=10, optimize_evidence=False,
    ).fit(np.zeros((2, 1)), np.zeros(2), anchor_indices=(0,), residual_indices=())
    matrix = np.zeros((len(pool), 1))
    config = _config(explore=0.0, cap=10, beta=0.0)

    first = propose_batch(pool, [], model, "maximize", 2, config, 3, feature_matrix=matrix, residual_indices=())
    shuffled = pool.sample(frac=1.0, random_state=22).reset_index(drop=True)
    second = propose_batch(shuffled, [], model, "maximize", 2, config, 3,
                           feature_matrix=matrix, residual_indices=())

    assert first["key"].tolist() == second["key"].tolist() == ["A1C", "A2C"]


def test_explore_scores_reduce_greedily_and_candidates_are_spread() -> None:
    cluster_count = 12
    matrix = np.repeat(np.eye(cluster_count), repeats=2, axis=0)
    count = len(matrix)
    pool = pd.DataFrame({
        "protein_id": ["PCLUSTER"] * count,
        "position": np.arange(1, count + 1),
        "wt": ["A"] * count,
        "mut": ["C"] * count,
    })
    model = GroupedBayesianLinear(
        tau_A=0.2, tau_R=0.2, sigma2=0.5, min_labels_for_evidence_fit=20, optimize_evidence=False,
    ).fit(np.zeros((1, cluster_count)), np.array([1.0]),
          anchor_indices=range(cluster_count), residual_indices=())
    batch = propose_batch(pool, [], model, "maximize", 6, _config(explore=1.0, cap=1), 2,
                          feature_matrix=matrix, residual_indices=())
    assert batch["reason"].eq("explore").all()
    assert np.all(np.diff(batch["epistemic_std"].to_numpy()) <= 1e-12)
    chosen = matrix[batch["position"].to_numpy() - 1]
    pairwise = np.sqrt(((chosen[:, None, :] - chosen[None, :, :]) ** 2).sum(axis=2))
    selected_min_distance = float(pairwise[np.triu_indices(len(chosen), k=1)].min())

    random_indices = np.random.default_rng(7).choice(count, size=6, replace=False)
    random_points = matrix[random_indices]
    random_pairwise = np.sqrt(((random_points[:, None, :] - random_points[None, :, :]) ** 2).sum(axis=2))
    random_average_distance = float(random_pairwise[np.triu_indices(len(random_points), k=1)].mean())
    assert selected_min_distance > random_average_distance


def test_ucb_zero_bonus_selects_planted_argmax_and_argmin() -> None:
    candidate_x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    pool = pd.DataFrame({
        "protein_id": ["PSIGN"] * 4,
        "position": np.arange(1, 5), "wt": ["A"] * 4, "mut": ["C"] * 4,
        "anchor": candidate_x[:, 0],
    })
    training_x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    model = GroupedBayesianLinear(
        tau_A=1e-4, tau_R=1.0, sigma2=0.01, min_labels_for_evidence_fit=10, optimize_evidence=False,
    ).fit(training_x, 4.0 * training_x[:, 0], anchor_indices=(0,), residual_indices=())
    config = _config(explore=0.0, cap=100, beta=0.0)
    maximize = propose_batch(pool, [], model, "maximize", 1, config, 1, feature_matrix=candidate_x, residual_indices=())
    minimize = propose_batch(pool, [], model, "minimize", 1, config, 1, feature_matrix=candidate_x, residual_indices=())
    assert maximize.iloc[0]["position"] == 4
    assert minimize.iloc[0]["position"] == 1


def test_cold_start_is_objective_agnostic_and_starts_at_stable_medoid() -> None:
    pool = _pool(positions=4, mutations_per_position=4)
    maximize = propose_batch(pool, [], None, "maximize", 5, _config(explore=0.0, cap=2), 30)
    minimize = propose_batch(pool.sample(frac=1.0, random_state=10), [], None, "minimize", 5,
                             _config(explore=1.0, cap=2), 30)
    assert maximize["key"].tolist() == minimize["key"].tolist()
    assert maximize.iloc[0]["key"] == minimize.iloc[0]["key"]
    assert maximize["reason"].eq("cold_start").all()
    assert maximize["mean"].isna().all() and maximize["epistemic_std"].isna().all()
    assert maximize.groupby("position").size().max() <= 2


def test_remaining_and_single_position_edge_cases() -> None:
    pool = _pool(positions=1, mutations_per_position=3)
    model = _model(pool)
    large = propose_batch(pool, [], model, "maximize", 20, _config(explore=0.0, cap=10), 1)
    assert len(large) == len(pool)
    single = propose_batch(pool, [], None, "maximize", 1, _config(cap=1), 1)
    assert len(single) == 1
    with pytest.raises(AcquisitionError, match="exceeds max_per_position capacity"):
        propose_batch(pool, [], None, "maximize", 3, _config(cap=2), 1)
    all_labeled = list(pool[["protein_id", "position", "wt", "mut"]].itertuples(index=False, name=None))
    empty = propose_batch(pool, all_labeled, model, "maximize", 5, _config(), 1)
    assert empty.empty
    assert tuple(empty.columns) == ("key", "mean", "epistemic_std", "score", "reason", "rank",
                                    "protein_id", "position", "wt", "mut")


def test_registered_baselines_share_interface_and_require_oracle_sign_explicitly() -> None:
    pool = _pool(positions=4, mutations_per_position=3)
    anchor = pool["ddg_pred"].to_numpy()
    assert STRATEGY_REGISTRY == {
        "random", "zeroshot_oracle_sign", "zeroshot_naive_sign", "adaptive_greedy",
        "max_variance", "adaptive_ucb", "adaptive_full",
    }
    random_a = propose_strategy("random", pool, [], None, "maximize", 4, _config(), 9)
    random_b = propose_strategy("random", pool, [], None, "maximize", 4, _config(), 9)
    assert random_a.equals(random_b)
    with pytest.raises(AcquisitionError, match="requires oracle_sign"):
        propose_strategy("zeroshot_oracle_sign", pool, [], None, "maximize", 3, _config(), 1,
                         anchor_values=anchor)
    oracle = propose_strategy("zeroshot_oracle_sign", pool, [], None, "maximize", 3, _config(), 1,
                              anchor_values=anchor, oracle_sign=-1)
    naive = propose_strategy("zeroshot_naive_sign", pool, [], None, "maximize", 3, _config(), 1,
                             anchor_values=anchor)
    assert oracle["mean"].max() < naive["mean"].min()
    model = _model(pool)
    assert len(propose_strategy("adaptive_greedy", pool, [], model, "maximize", 4, _config(), 2)) == 4
    assert len(propose_strategy("adaptive_ucb", pool, [], model, "maximize", 4, _config(), 2)) == 4
    assert len(propose_strategy("adaptive_full", pool, [], model, "maximize", 4, _config(), 2)) == 4
    assert len(propose_strategy("max_variance", pool, [], model, "maximize", 4, _config(), 2)) == 4


def test_bad_keys_features_and_request_fail_loudly() -> None:
    pool = _pool()
    model = _model(pool)
    with pytest.raises(AcquisitionError, match="positive integer"):
        propose_batch(pool, [], model, "maximize", 0, _config(), 1)
    with pytest.raises(AcquisitionError, match="objective must be one of"):
        propose_batch(pool, [], model, "other", 2, _config(), 1)
    with pytest.raises(AcquisitionError, match="not in the candidate pool"):
        propose_batch(pool, [("PTEST", 99, "A", "C")], model, "maximize", 2, _config(), 1)
    with pytest.raises(AcquisitionError, match="non-finite value"):
        bad_features = _design(pool)
        bad_features[0, 0] = np.nan
        propose_batch(pool, [], model, "maximize", 2, _config(), 1, feature_matrix=bad_features)
    with pytest.raises(AcquisitionError, match="unknown strategy"):
        propose_strategy("not_registered", pool, [], model, "maximize", 2, _config(), 1)
