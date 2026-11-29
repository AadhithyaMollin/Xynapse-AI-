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
