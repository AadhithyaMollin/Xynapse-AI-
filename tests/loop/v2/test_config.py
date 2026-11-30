from __future__ import annotations

from copy import deepcopy

import pytest

from xynapse.loop.v2.config import V2ConfigError, load_v2_config, validate_v2_config


def test_v2_config_loads_strict_defaults() -> None:
    config = load_v2_config()
    assert config["min_labels_for_posterior_update"] == 4
    assert config["direction_resolve_p"] == 0.95
    assert config["strategy_defaults"]["position_cap"] == "none"
    assert config["strategy_defaults"]["ucb_beta"] == 1.0
    assert config["strategy_defaults"]["no_meta_tau_P"] == 1.0
    assert config["inflation_clip"] == [0.5, 4.0]
    assert config["reliability_bins"] == 10


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda config: config.update(unregistered=True), "unknown keys"),
        (lambda config: config["em"].update(extra=1), "em has unknown keys"),
        (lambda config: config.update(reliability_bins=0), "reliability_bins"),
        (lambda config: config["strategy_defaults"].update(extra=1), "strategy_defaults has unknown keys"),
        (lambda config: config.update(direction_resolve_p=0.5), "direction_resolve_p"),
        (lambda config: config["strategy_defaults"].update(position_cap=2), "position_cap"),
        (lambda config: config["strategy_defaults"].update(ucb_beta=-1.0), "ucb_beta"),
        (lambda config: config["strategy_defaults"].update(no_meta_tau_P=0.0), "no_meta_tau_P"),
    ],
)
def test_v2_config_rejects_unknown_or_invalid_values(mutate, message: str) -> None:
    source = load_v2_config()
    candidate = deepcopy(source)
    mutate(candidate)
    with pytest.raises(V2ConfigError, match=message):
        validate_v2_config(candidate)


def _preregistered_config() -> dict[str, object]:
    config = deepcopy(load_v2_config())
    config["assays"] = {
        "stability": {"S_D": "D", "S_C": "C"},
        "function": {"F_D": "D", "F_C": "C"},
    }
    config["evaluation"] = {
        "n_seeds_dev": 10,
        "n_seeds_confirm": 10,
        "dev_config_count": 10,
        "conditions": ["as_is", "sign_flipped"],
        "primary_metric": "NEF@B",
        "B": 72,
        "bootstrap_resamples": 2000,
        "bootstrap_seed": 20261129,
        "primary_alpha": 0.05,
        "dev_grid": {
            "ts_scale": [0.7, 1.0, 1.4],
            "ell": [0, 2, 5],
            "position_cap": ["none", 3, 6],
            "prior_tempering": [1.0, 0.5, 0.25],
        },
    }
    return config


def test_v2_config_validates_registered_assignments_and_analysis_plan() -> None:
    result = validate_v2_config(_preregistered_config())
    assert result["assays"]["stability"]["S_C"] == "C"
    assert result["evaluation"]["B"] == result["batch_size"] * result["rounds"]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda config: config.pop("evaluation"), "supplied together"),
        (lambda config: config["assays"]["function"].update(S_D="D"), "multiple targets"),
        (lambda config: config["evaluation"].update(B=71), "evaluation.B"),
        (lambda config: config["evaluation"].update(unregistered=True), "evaluation has unknown keys"),
        (lambda config: config["evaluation"]["dev_grid"].update(ell=[0, 2]), "preregistered one-at-a-time grid"),
        (lambda config: config["evaluation"].update(n_seeds_confirm=9), "at least 10"),
        (lambda config: config["evaluation"].update(bootstrap_resamples=1000), "must be 2000"),
    ],
)
def test_v2_config_rejects_invalid_preregistration(mutate, message: str) -> None:
    candidate = _preregistered_config()
    mutate(candidate)
    with pytest.raises(V2ConfigError, match=message):
        validate_v2_config(candidate)
