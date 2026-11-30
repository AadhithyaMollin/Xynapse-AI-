from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re

import pytest
import yaml

from xynapse.loop.config import ConfigError, load_config, validate_config

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "loop.yaml"


def _default() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def test_default_config_loads_with_expected_contract() -> None:
    config = load_config(CONFIG_PATH)
    assert config["seed_base"] == 20261129
    assert config["batch_size"] == 12
    assert config["dev_grid"]["max_per_position"] == [1, 2, 3]
    assert config["default_prior"] == {"tau_A": 0.01, "tau_R": 10.0, "sigma2": 1.0}
    assert len(config["proteins"]["benchmark"]) == 12
    assert len(config["proteins"]["case_studies"]) == 6
    assert "synthetic" not in config


def test_unknown_top_level_and_nested_keys_are_rejected() -> None:
    config = _default()
    config["surprise"] = True
    with pytest.raises(ConfigError, match="unknown keys.*surprise"):
        validate_config(config)

    config = _default()
    config["default_prior"]["extra"] = 1.0
    with pytest.raises(ConfigError, match="default_prior.*unknown keys.*extra"):
        validate_config(config)

    config = _default()
    config["synthetic"] = {}
    with pytest.raises(ConfigError, match="unknown keys.*synthetic"):
        validate_config(config)


def test_integer_and_range_errors_are_actionable() -> None:
    for field, bad_value, expected in (
        ("batch_size", -1, "batch_size must be a positive integer"),
        ("rounds", 0, "rounds must be a positive integer"),
        ("top_q", 0, "top_q must be strictly between 0 and 1"),
        ("top_q", 1, "top_q must be strictly between 0 and 1"),
        ("top_q", float("nan"), "top_q must be a finite number"),
        ("ucb_beta", -0.1, "ucb_beta must be non-negative"),
        ("explore_frac", 1.1, "explore_frac must be in [0, 1]"),
        ("interval_nominal", 1.0, "interval_nominal must be strictly between 0 and 1"),
        ("bootstrap_B", True, "bootstrap_B must be a positive integer"),
    ):
        config = _default()
        config[field] = bad_value
        with pytest.raises(ConfigError, match=re.escape(expected)):
            validate_config(config)


def test_default_prior_must_be_positive_and_anchor_less_shrunk() -> None:
    config = _default()
    config["default_prior"]["tau_A"] = 0.0
    with pytest.raises(ConfigError, match="tau_A must be strictly positive"):
        validate_config(config)

    config = _default()
    config["default_prior"]["tau_A"] = 11.0
    with pytest.raises(ConfigError, match="tau_A must be smaller"):
        validate_config(config)


def test_dev_grid_lists_are_nonempty_and_range_checked() -> None:
    config = _default()
    config["dev_grid"]["ucb_beta"] = 0.5
    with pytest.raises(ConfigError, match="dev_grid.ucb_beta must be a non-empty list"):
        validate_config(config)

    config = _default()
    config["dev_grid"]["explore_frac"] = []
    with pytest.raises(ConfigError, match="dev_grid.explore_frac must be a non-empty list"):
        validate_config(config)

    config = _default()
    config["dev_grid"]["max_per_position"] = [0]
    with pytest.raises(ConfigError, match=re.escape("dev_grid.max_per_position[] must be a positive integer")):
        validate_config(config)


def test_protein_assignment_splits_and_duplicates_are_rejected() -> None:
    config = _default()
    config["proteins"]["benchmark"][0]["split"] = "demo_only"
    with pytest.raises(ConfigError, match="split must be one of \\['dev', 'test'\\]"):
        validate_config(config)

    config = _default()
    config["proteins"]["case_studies"][0]["split"] = "test"
    with pytest.raises(ConfigError, match="split must be one of \\['demo_only'\\]"):
        validate_config(config)

    config = _default()
    config["proteins"]["benchmark"].append(dict(config["proteins"]["benchmark"][0]))
    with pytest.raises(ConfigError, match="duplicate protein/target/assay assignment"):
        validate_config(config)


def test_config_rejects_test_fixture_generation_settings() -> None:
    config = _default()
    config["synthetic"] = {"sequence_length": 1}
    with pytest.raises(ConfigError, match="unknown keys.*synthetic"):
        validate_config(config)


def test_loader_reports_source_path_for_missing_or_invalid_yaml(tmp_path: Path) -> None:
    missing = tmp_path / "absent.yaml"
    with pytest.raises(ConfigError, match="absent.yaml.*could not read config"):
        load_config(missing)

    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("root: [", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid.yaml.*invalid YAML"):
        load_config(invalid)
