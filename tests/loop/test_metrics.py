from __future__ import annotations

import pytest

from xynapse.loop.metrics import (
    MetricError,
    aggregate_episode_metrics,
    best_found_percentile,
    bootstrap_mean_interval,
    discovery_curve_auc,
    enrichment_factor_naive,
    enrichment_factor_vectorized,
    top_q_keys,
)


def _keys(count: int) -> list[tuple[str, int, str, str]]:
    return [("PTEST", index + 1, "A", "C") for index in range(count)]


def test_top_q_and_enrichment_factor_match_hand_computation_both_objectives() -> None:
    keys = _keys(10)
    values = list(range(10))
    top = top_q_keys(keys, values, 0.2, "maximize")
    assert top == (keys[9], keys[8])
    queried = [keys[9], keys[8], keys[2], keys[1]]
    vectorized = enrichment_factor_vectorized(queried, top, 0.2)
    naive = enrichment_factor_naive(queried, top, 0.2)
    assert vectorized == naive == pytest.approx(2.5)
    assert top_q_keys(keys, values, 0.2, "minimize") == (keys[0], keys[1])


def test_top_q_ties_break_by_stable_mutation_key() -> None:
    keys = [("PTEST", 2, "A", "C"), ("PTEST", 1, "A", "C"), ("PTEST", 3, "A", "C")]
    assert top_q_keys(keys, [1.0, 1.0, 1.0], 0.34, "maximize") == (keys[1], keys[0])


def test_best_found_percentile_matches_brute_force_for_both_objectives() -> None:
    pool = [1.0, 4.0, 2.0, 5.0, 3.0]
    assert best_found_percentile(pool, [2.0, 4.0], "maximize") == pytest.approx(0.8)
    assert best_found_percentile(pool, [2.0, 4.0], "minimize") == pytest.approx(0.8)


def test_discovery_curve_auc_matches_hand_calculation() -> None:
    assert discovery_curve_auc([1, 2], [2, 4], total_budget=4) == pytest.approx(0.25)


def test_bootstrap_interval_and_assay_level_comparisons_are_deterministic() -> None:
    assert bootstrap_mean_interval([1.0, 2.0, 3.0], B=500, seed=8) == bootstrap_mean_interval(
        [1.0, 2.0, 3.0], B=500, seed=8
    )
    episodes = []
    for assay in ("A", "B"):
        for seed, adaptive, random in ((0, 2.0, 1.0), (1, 3.0, 2.0)):
            for strategy, value in (("adaptive_full", adaptive), ("random", random), ("zeroshot_oracle_sign", 2.5)):
                episodes.append({
                    "assay_id": assay, "condition": "as_is", "strategy": strategy, "seed": seed,
                    "metrics": {"EF@B": value},
                })
    summary = aggregate_episode_metrics(episodes, bootstrap_B=200, seed=10)
    assert len(summary["by_assay_condition_strategy"]) == 6
    assert summary["across_assay_comparisons"]["as_is:adaptive_full_vs_random"] == {
        "wins": 2, "ties": 0, "losses": 0,
    }
    assert summary["wilcoxon_primary_ef"]["as_is:adaptive_full_vs_random"]["status"] == "descriptive only"


def test_metrics_reject_invalid_or_undefined_inputs() -> None:
    with pytest.raises(MetricError, match="EF is undefined"):
        enrichment_factor_vectorized([], _keys(1), 0.1)
    with pytest.raises(MetricError, match="duplicate mutation keys"):
        top_q_keys([_keys(1)[0], _keys(1)[0]], [1.0, 2.0], 0.5, "maximize")
    with pytest.raises(MetricError, match="q must be strictly between"):
        enrichment_factor_naive(_keys(1), _keys(1), 1.0)
