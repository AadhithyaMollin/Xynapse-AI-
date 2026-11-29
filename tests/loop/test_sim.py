from __future__ import annotations

from dataclasses import replace
import time

import numpy as np
import pandas as pd
import pytest

import xynapse.loop.sim as sim_module
from xynapse.loop.acquire import propose_strategy
from xynapse.loop.config import load_config
from xynapse.loop.metrics import bootstrap_mean_interval, top_q_keys
from xynapse.loop.oracle import SealedOracle
from xynapse.loop.sim import intersect_scored_pool, simulate_episode
from xynapse.loop.synthetic import make_synthetic_assay


def _config(*, rounds: int = 2, batch_size: int = 4, bootstrap_B: int = 80) -> dict:
    config = load_config()
    config["rounds"] = rounds
    config["batch_size"] = batch_size
    config["bootstrap_B"] = bootstrap_B
    config["min_labels_for_direction"] = 4
    return config


def test_pool_intersection_and_top_q_use_only_scored_labeled_overlap() -> None:
    assay = make_synthetic_assay(9, sequence_length=6, assay_id="SYNTH-INTERSECTION")
    keys = tuple(assay.labels)
    scored = assay.candidate_pool
    labeled_subset = keys[::2]
    intersection = intersect_scored_pool(scored, assay.feature_matrix, labeled_subset)
    assert intersection.n_scored == 19 * 6
    assert intersection.n_oracle == len(labeled_subset)
    assert intersection.n_intersection == len(labeled_subset)
    assert intersection.n_scored_without_label == len(scored) - len(labeled_subset)
    assert intersection.n_labeled_without_score == 0
    values = np.asarray([assay.labels[key] for key in intersection.keys])
    top = top_q_keys(intersection.keys, values, 0.10, "maximize")
    assert len(top) == max(1, int(np.ceil(0.10 * len(intersection.keys))))
    np.testing.assert_array_equal(intersection.feature_matrix,
                                  assay.feature_matrix[[tuple(key) in set(labeled_subset) for key in scored.itertuples(index=False, name=None)]])


def test_sealing_guard_oracle_is_never_passed_to_strategy(monkeypatch: pytest.MonkeyPatch) -> None:
    assay = make_synthetic_assay(12, sequence_length=6, assay_id="SYNTH-SEALED")
    truth = dict(assay.labels)

    class PoisonedOracle:
        def __init__(self, values):
            self.__values = dict(values)
            self.__pool_keys = tuple(sorted(values))

        @property
        def pool_keys(self):
            return self.__pool_keys

        def query(self, keys):
            return [self.__values[key] for key in keys]

        def __getattr__(self, name):
            raise AssertionError(f"strategy/simulator tried unexpected oracle access: {name}")

    original = sim_module.propose_strategy

    def guard_strategy(*args, **kwargs):
        assert len(args) == 8
        assert all(value is not PoisonedOracle for value in args)
        assert "oracle" not in kwargs and "evaluation_labels" not in kwargs
        return original(*args, **kwargs)

    monkeypatch.setattr(sim_module, "propose_strategy", guard_strategy)
    result = simulate_episode(
        assay, "adaptive_full", _config(), seed=6, oracle=PoisonedOracle(truth), evaluation_labels=truth,
    )
    assert result["data_origin"] == "SYNTHETIC"
    assert result["banner"] == "SYNTHETIC — NOT REAL DATA"
    assert result["metrics"]["n_queried"] == 8


def test_unqueried_label_permutation_cannot_change_next_proposal() -> None:
    assay = make_synthetic_assay(19, sequence_length=7, assay_id="SYNTH-CAUSAL")
    config = _config(rounds=4, batch_size=3, bootstrap_B=20)
    keys = tuple(sorted(assay.labels))
    key_rows = assay.candidate_pool
    matrix = assay.feature_matrix
    original_labels = dict(assay.labels)
    permuted_labels = dict(original_labels)
    history_a: list[tuple[tuple[str, int, str, str], float]] = []
    history_b: list[tuple[tuple[str, int, str, str], float]] = []
    changed_unqueried = False

    def fitted(history):
        if not history:
            return None
        lookup = {key: index for index, key in enumerate(keys)}
        x = np.vstack([matrix[lookup[key]] for key, _ in history])
        y = np.asarray([value for _, value in history])
        prior = config["default_prior"]
        from xynapse.loop.model import GroupedBayesianLinear

        return GroupedBayesianLinear(
            tau_A=prior["tau_A"], tau_R=prior["tau_R"], sigma2=prior["sigma2"],
            min_labels_for_evidence_fit=config["min_labels_for_evidence_fit"], optimize_evidence=False,
        ).fit(x, y, anchor_indices=(0, 1, 2), residual_indices=range(3, matrix.shape[1]))

    for round_index in range(config["rounds"]):
        model_a, model_b = fitted(history_a), fitted(history_b)
        options = {"feature_matrix": matrix, "residual_indices": range(3, matrix.shape[1]),
                   "anchor_values": assay.anchor_values}
        proposal_a = propose_strategy(
            "adaptive_full", key_rows, [key for key, _ in history_a], model_a, "maximize",
            config["batch_size"], config, 40 + round_index, **options,
        )
        proposal_b = propose_strategy(
            "adaptive_full", key_rows, [key for key, _ in history_b], model_b, "maximize",
            config["batch_size"], config, 40 + round_index, **options,
        )
        assert proposal_a.equals(proposal_b)
        batch = [
            (str(row.protein_id), int(row.position), str(row.wt), str(row.mut))
            for row in proposal_a.itertuples(index=False)
        ]
        for key in batch:
            permuted_labels[key] = original_labels[key]
        for key in batch:
            history_a.append((key, original_labels[key]))
            history_b.append((key, permuted_labels[key]))
        unqueried = [key for key in keys if key not in {item[0] for item in history_b}]
        before = [permuted_labels[key] for key in unqueried]
        rotated = before[1:] + before[:1]
        for key, value in zip(unqueried, rotated):
            permuted_labels[key] = value
        changed_unqueried |= any(permuted_labels[key] != original_labels[key] for key in unqueried)
    assert changed_unqueried
    assert history_a == history_b


def test_sign_flip_symmetry_and_naive_zero_shot_degradation() -> None:
    assay = make_synthetic_assay(33, sequence_length=10, assay_id="SYNTH-FLIP")
    config = _config(rounds=3, batch_size=4, bootstrap_B=100)
    adaptive_as_is = simulate_episode(assay, "adaptive_full", config, seed=17, condition="as_is")
    adaptive_flipped = simulate_episode(assay, "adaptive_full", config, seed=17, condition="sign_flipped")
    assert [row["batch_keys"] for row in adaptive_as_is["rounds"]] == [
        row["batch_keys"] for row in adaptive_flipped["rounds"]
    ]
    assert adaptive_as_is["metrics"]["EF@B"] == pytest.approx(adaptive_flipped["metrics"]["EF@B"], abs=1e-12)

    naive_as_is = simulate_episode(assay, "zeroshot_naive_sign", config, seed=17, condition="as_is")
    naive_flipped = simulate_episode(assay, "zeroshot_naive_sign", config, seed=17, condition="sign_flipped")
    assert naive_as_is["metrics"]["EF@B"] > naive_flipped["metrics"]["EF@B"]

    oracle_as_is = simulate_episode(assay, "zeroshot_oracle_sign", config, seed=17, condition="as_is")
    oracle_flipped = simulate_episode(assay, "zeroshot_oracle_sign", config, seed=17, condition="sign_flipped")
    assert oracle_as_is["metrics"]["EF@B"] == pytest.approx(oracle_flipped["metrics"]["EF@B"], abs=1e-12)


def test_strong_inverted_signal_resolves_direction_after_eight_or_more_labels() -> None:
    synthetic_config = dict(load_config()["synthetic"])
    synthetic_config["anchor_effect_scale"] = 2.5
    assay = make_synthetic_assay(58, sequence_length=10, assay_id="SYNTH-INVERTED", inverted=True,
                                 config=synthetic_config)
    result = simulate_episode(assay, "adaptive_full", _config(rounds=3, batch_size=4, bootstrap_B=250), seed=11)
    final = result["rounds"][-1]
    assert final["cumulative_queries"] >= 8
    assert final["direction_state"] == "resolved_negative"
    assert final["direction_correct"] is True


def test_negative_control_adaptive_ef_bootstrap_interval_contains_one() -> None:
    config = _config(rounds=2, batch_size=6, bootstrap_B=30)
    ef_values = []
    for seed in range(30):
        assay = make_synthetic_assay(seed, sequence_length=8, assay_id=f"SYNTH-NULL-{seed}")
        rng = np.random.default_rng(seed + 1000)
        shuffled = rng.permutation(np.asarray(list(assay.labels.values()), dtype=float))
        null_labels = dict(zip(sorted(assay.labels), shuffled))
        null_assay = replace(assay, labels=null_labels)
        episode = simulate_episode(null_assay, "adaptive_full", config, seed=seed)
        ef_values.append(episode["metrics"]["EF@B"])
    _, ci_low, ci_high = bootstrap_mean_interval(ef_values, B=1000, seed=99)
    assert ci_low <= 1.0 <= ci_high


def test_strong_planted_signal_beats_random_across_fixed_seeds() -> None:
    config = _config(rounds=3, batch_size=4, bootstrap_B=30)
    synthetic_config = dict(load_config()["synthetic"])
    synthetic_config["anchor_effect_scale"] = 2.5
    adaptive = []
    random = []
    for seed in range(8):
        assay = make_synthetic_assay(seed + 80, sequence_length=8, assay_id=f"SYNTH-STRONG-{seed}",
                                     config=synthetic_config)
        adaptive.append(simulate_episode(assay, "adaptive_full", config, seed=seed)["metrics"]["EF@B"])
        random.append(simulate_episode(assay, "random", config, seed=seed)["metrics"]["EF@B"])
    assert float(np.mean(adaptive)) > float(np.mean(random)) + 0.25


def test_large_pool_six_round_episode_completes_within_resource_bound() -> None:
    assay = make_synthetic_assay(91, sequence_length=400, assay_id="SYNTH-LARGE")
    config = _config(rounds=6, batch_size=12, bootstrap_B=20)
    started = time.perf_counter()
    episode = simulate_episode(assay, "adaptive_full", config, seed=5)
    elapsed = time.perf_counter() - started
    assert episode["pool"]["n_intersection"] == 19 * 400
    assert episode["metrics"]["n_queried"] == 6 * 12
    assert elapsed < 90.0
