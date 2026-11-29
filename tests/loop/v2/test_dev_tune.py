from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from xynapse.loop.v2.meta import AssayData
from scripts.loop_v2_dev_tune import (
    DevTuneError,
    _axis_winners,
    _episode_nef,
    _normalized_enrichment,
    _objective_for_target,
    _one_at_a_time_configs,
    _require_committed_preregistration,
    _select_donors,
    _source_checksums,
)


def _config() -> dict:
    return {
        "strategy_defaults": {
            "ts_scale": 1.0,
            "ell": 2,
            "position_cap": "none",
            "prior_tempering": 1.0,
        },
        "evaluation": {
            "dev_grid": {
                "ts_scale": [0.7, 1.0, 1.4],
                "ell": [0, 2, 5],
                "position_cap": ["none", 3, 6],
                "prior_tempering": [1.0, 0.5, 0.25],
            },
        },
    }


def test_effective_budget_nef_is_ceiling_normalized() -> None:
    ef, ceiling, nef = _normalized_enrichment(2, 8, 3, 0.1)
    assert ef == pytest.approx(2.5)
    assert ceiling == pytest.approx(3.75)
    assert nef == pytest.approx(2 / 3)


def test_nef_rejects_empty_or_inconsistent_query_counts() -> None:
    with pytest.raises(DevTuneError, match="invalid EF inputs"):
        _normalized_enrichment(1, 0, 1, 0.1)
    with pytest.raises(DevTuneError, match="invalid EF inputs"):
        _normalized_enrichment(3, 2, 1, 0.1)


def test_target_objective_must_be_unambiguous_in_v1_config() -> None:
    config = {
        "proteins": {
            "benchmark": [
                {"target": "stability", "objective": "minimize"},
                {"target": "function", "objective": "maximize"},
            ],
            "case_studies": [],
        },
    }

    assert _objective_for_target("stability", config) == "minimize"
    config["proteins"]["case_studies"] = [
        {"target": "stability", "objective": "maximize"},
    ]
    with pytest.raises(DevTuneError, match="does not define one objective"):
        _objective_for_target("stability", config)


def test_results_are_gated_until_preregistration_source_is_committed() -> None:
    with pytest.raises(DevTuneError, match="R16"):
        _require_committed_preregistration({
            "preregistration_commit": None,
            "data_origin": "REAL",
            "status": "pre-registration amendment; no v2 performance metrics computed",
        })


def test_checkpoint_code_provenance_hashes_are_sha256s() -> None:
    checksums = _source_checksums()
    assert checksums
    assert all(len(value) == 64 for value in checksums.values())


def test_donor_selection_excludes_c_assays_and_evaluated_cluster() -> None:
    def assay(assay_id: str, protein_id: str, cluster_id: str) -> AssayData:
        return AssayData(
            assay_id=assay_id,
            protein_id=protein_id,
            cluster_id=cluster_id,
            X=np.ones((2, 1)),
            Z=np.ones((2, 1)),
            y=np.ones(2),
            feature_names=("esm_llr",),
            anchor_indices=(0,),
            residual_indices=(),
        )

    evaluated = assay("eval", "p-eval", "cluster-eval")
    d_assay = assay("d", "p-d", "cluster-d")
    same_cluster = assay("same-cluster", "p-other", "cluster-eval")
    c_assay = assay("c", "p-c", "cluster-c")
    data = {
        "p-d": (d_assay, pd.DataFrame(), "y"),
        "p-other": (same_cluster, pd.DataFrame(), "y"),
        "p-c": (c_assay, pd.DataFrame(), "y"),
    }

    assert _select_donors(
        data,
        {"p-d": "D", "p-other": "D", "p-c": "C"},
        evaluated,
    ) == [d_assay]


def test_episode_metric_is_independently_recomputed_from_saved_keys() -> None:
    labels = {
        ("p", 1, "A", "C"): 4.0,
        ("p", 1, "A", "D"): 3.0,
        ("p", 1, "A", "E"): 2.0,
        ("p", 1, "A", "F"): 1.0,
    }
    episode = {
        "metrics": {"EF@B": 1.0, "hits_in_top_q": 1, "n_queried": 2},
        "pool": {"top_q_count": 2},
        "rounds": [{"batch_keys": [["p", 1, "A", "C"], ["p", 1, "A", "E"]]}],
    }

    metrics = _episode_nef(episode, labels, 0.5, "maximize")

    assert metrics == {
        "EF@B": 1.0,
        "EF_ceiling": 2.0,
        "NEF@B": 0.5,
        "effective_budget": 2,
    }
    episode["metrics"]["EF@B"] = 1.5
    with pytest.raises(DevTuneError, match="independent EF check differs"):
        _episode_nef(episode, labels, 0.5, "maximize")


def test_registered_one_at_a_time_grid_has_nine_candidates() -> None:
    candidates = _one_at_a_time_configs(_config())
    assert len(candidates) == 9
    assert len({candidate["config_id"] for candidate in candidates}) == 9
    assert sum(candidate["config_id"] == "default" for candidate in candidates) == 1


def test_axis_ties_prefer_registered_default() -> None:
    config = _config()
    candidates = _one_at_a_time_configs(config)
    scores = {candidate["config_id"]: 1.0 for candidate in candidates}
    winners = _axis_winners(candidates, scores, config["strategy_defaults"])
    assert winners == config["strategy_defaults"]
