"""Strict configuration loading for the v2 Lab Loop."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, NoReturn, cast

import yaml


class V2ConfigError(ValueError):
    """Raised when a v2 Lab Loop configuration is malformed."""


_TOP_KEYS = {
    "schema_version",
    "seed_base",
    "batch_size",
    "rounds",
    "top_q",
    "min_labels_for_posterior_update",
    "direction_resolve_p",
    "em",
    "loo_min_labels",
    "inflation_clip",
    "interval_nominal",
    "reliability_bins",
    "strategy_defaults",
    "assays",
    "evaluation",
}
_BASE_TOP_KEYS = _TOP_KEYS - {"assays", "evaluation"}
_EM_KEYS = {"max_iter", "tol"}
_STRATEGY_KEYS = {"ts_scale", "ell", "position_cap", "prior_tempering", "ucb_beta", "no_meta_tau_P"}
_ASSAY_TARGETS = {"stability", "function"}
_EVALUATION_KEYS = {
    "n_seeds_dev", "n_seeds_confirm", "dev_config_count", "conditions",
    "primary_metric", "B", "bootstrap_resamples", "bootstrap_seed",
    "primary_alpha", "dev_grid",
}
_DEV_GRID_KEYS = {"ts_scale", "ell", "position_cap", "prior_tempering"}


def _fail(source: str, message: str) -> NoReturn:
    raise V2ConfigError(f"{source}: {message}")


def _mapping(
    value: object,
    name: str,
    source: str,
    expected: set[str],
    required: set[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(source, f"{name} must be a mapping")
    mapping = cast(dict[str, Any], value)
    if any(not isinstance(key, str) for key in mapping):
        _fail(source, f"{name} keys must be strings")
    unknown = sorted(set(mapping) - expected)
    missing = sorted((expected if required is None else required) - set(mapping))
    if unknown:
        _fail(source, f"{name} has unknown keys: {unknown}")
    if missing:
        _fail(source, f"{name} is missing keys: {missing}")
    return dict(mapping)


def _finite_number(value: object, name: str, source: str, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        _fail(source, f"{name} must be a finite number, got {value!r}")
    result = float(value)
    if minimum is not None and result < minimum:
        _fail(source, f"{name} must be at least {minimum}, got {result}")
    return result


def _positive_int(value: object, name: str, source: str, *, allow_zero: bool = False) -> int:
    lower = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, int) or value < lower:
        qualifier = "non-negative" if allow_zero else "positive"
        _fail(source, f"{name} must be a {qualifier} integer, got {value!r}")
    return value


def validate_v2_config(raw: object, *, source: str = "<mapping>") -> dict[str, Any]:
    """Validate a v2 config, rejecting unknown keys at every supported level."""
    config = _mapping(raw, "config", source, _TOP_KEYS, _BASE_TOP_KEYS)
    if config["schema_version"] != 1 or type(config["schema_version"]) is not int:
        _fail(source, "schema_version must be the integer 1")
    _positive_int(config["seed_base"], "seed_base", source, allow_zero=True)
    _positive_int(config["batch_size"], "batch_size", source)
    _positive_int(config["rounds"], "rounds", source)

    top_q = _finite_number(config["top_q"], "top_q", source)
    if not 0.0 < top_q < 1.0:
        _fail(source, f"top_q must be strictly between 0 and 1, got {top_q}")
    _positive_int(
        config["min_labels_for_posterior_update"],
        "min_labels_for_posterior_update",
        source,
    )
    direction_resolve_p = _finite_number(config["direction_resolve_p"], "direction_resolve_p", source)
    if not 0.5 < direction_resolve_p < 1.0:
        _fail(source, f"direction_resolve_p must be in (0.5, 1), got {direction_resolve_p}")
    _positive_int(config["loo_min_labels"], "loo_min_labels", source)
    interval_nominal = _finite_number(config["interval_nominal"], "interval_nominal", source)
    if not 0.0 < interval_nominal < 1.0:
        _fail(source, f"interval_nominal must be strictly between 0 and 1, got {interval_nominal}")
    _positive_int(config["reliability_bins"], "reliability_bins", source)

    em = _mapping(config["em"], "em", source, _EM_KEYS)
    _positive_int(em["max_iter"], "em.max_iter", source)
    if _finite_number(em["tol"], "em.tol", source) <= 0.0:
        _fail(source, "em.tol must be strictly positive")

    clip = config["inflation_clip"]
    if not isinstance(clip, list) or len(clip) != 2:
        _fail(source, "inflation_clip must be a two-element list")
    clip_values = [
        _finite_number(value, f"inflation_clip[{index}]", source)
        for index, value in enumerate(clip)
    ]
    if clip_values[0] <= 0.0 or clip_values[0] >= clip_values[1]:
        _fail(source, "inflation_clip must contain increasing, strictly positive bounds")

    strategy = _mapping(config["strategy_defaults"], "strategy_defaults", source, _STRATEGY_KEYS)
    if _finite_number(strategy["ts_scale"], "strategy_defaults.ts_scale", source) <= 0.0:
        _fail(source, "strategy_defaults.ts_scale must be strictly positive")
    _positive_int(strategy["ell"], "strategy_defaults.ell", source, allow_zero=True)
    cap = strategy["position_cap"]
    if cap not in {"none", 3, 6} or type(cap) not in (str, int):
        _fail(source, "strategy_defaults.position_cap must be 'none', 3, or 6")
    if _finite_number(strategy["prior_tempering"], "strategy_defaults.prior_tempering", source) <= 0.0:
        _fail(source, "strategy_defaults.prior_tempering must be strictly positive")
    if float(strategy["prior_tempering"]) > 1.0:
        _fail(source, "strategy_defaults.prior_tempering must be at most 1")
    if _finite_number(strategy["ucb_beta"], "strategy_defaults.ucb_beta", source) < 0.0:
        _fail(source, "strategy_defaults.ucb_beta must be non-negative")
    if _finite_number(strategy["no_meta_tau_P"], "strategy_defaults.no_meta_tau_P", source) <= 0.0:
        _fail(source, "strategy_defaults.no_meta_tau_P must be strictly positive")

    config["em"] = em
    config["inflation_clip"] = clip_values
    config["strategy_defaults"] = strategy

    prereg_keys = {"assays", "evaluation"}.intersection(config)
    if prereg_keys and prereg_keys != {"assays", "evaluation"}:
        _fail(source, "assays and evaluation must be supplied together")
    if prereg_keys:
        _validate_assay_assignments(config["assays"], source)
        _validate_evaluation(config["evaluation"], config, source)
    return config


def _validate_assay_assignments(value: object, source: str) -> None:
    targets = _mapping(value, "assays", source, _ASSAY_TARGETS)
    seen: set[str] = set()
    for target in sorted(_ASSAY_TARGETS):
        entries = targets[target]
        if not isinstance(entries, dict) or not entries:
            _fail(source, f"assays.{target} must map assay IDs to D/C stages")
        for assay_id, stage in entries.items():
            if not isinstance(assay_id, str) or not assay_id.strip():
                _fail(source, f"assays.{target} IDs must be non-empty strings")
            if assay_id in seen:
                _fail(source, f"assay ID {assay_id!r} appears under multiple targets")
            if stage not in {"D", "C"}:
                _fail(source, f"assays.{target}.{assay_id} must be D or C")
            seen.add(assay_id)


def _validate_evaluation(value: object, config: dict[str, Any], source: str) -> None:
    evaluation = _mapping(value, "evaluation", source, _EVALUATION_KEYS)
    for name in ("n_seeds_dev", "n_seeds_confirm"):
        if _positive_int(evaluation[name], f"evaluation.{name}", source) < 10:
            _fail(source, f"evaluation.{name} must be at least 10")
    for name in ("dev_config_count", "B", "bootstrap_resamples"):
        _positive_int(evaluation[name], f"evaluation.{name}", source)
    _positive_int(evaluation["bootstrap_seed"], "evaluation.bootstrap_seed", source, allow_zero=True)
    alpha = _finite_number(evaluation["primary_alpha"], "evaluation.primary_alpha", source)
    if not 0.0 < alpha < 1.0:
        _fail(source, "evaluation.primary_alpha must be strictly between 0 and 1")
    if evaluation["primary_metric"] != "NEF@B":
        _fail(source, "evaluation.primary_metric must be NEF@B")
    expected_B = int(config["batch_size"]) * int(config["rounds"])
    if evaluation["B"] != expected_B:
        _fail(source, f"evaluation.B must equal batch_size * rounds ({expected_B})")
    if evaluation["conditions"] != ["as_is", "sign_flipped"]:
        _fail(source, "evaluation.conditions must be [as_is, sign_flipped]")
    if evaluation["bootstrap_resamples"] != 2000:
        _fail(source, "evaluation.bootstrap_resamples must be 2000")
    if evaluation["primary_alpha"] != 0.05:
        _fail(source, "evaluation.primary_alpha must be 0.05")
    if evaluation["bootstrap_seed"] != config["seed_base"]:
        _fail(source, "evaluation.bootstrap_seed must equal seed_base")
    grid = _mapping(evaluation["dev_grid"], "evaluation.dev_grid", source, _DEV_GRID_KEYS)
    expected_grid = {
        "ts_scale": [0.7, 1.0, 1.4],
        "ell": [0, 2, 5],
        "position_cap": ["none", 3, 6],
        "prior_tempering": [1.0, 0.5, 0.25],
    }
    if grid != expected_grid:
        _fail(source, "evaluation.dev_grid must equal the preregistered one-at-a-time grid")
    for name, values in grid.items():
        if not isinstance(values, list) or not values:
            _fail(source, f"evaluation.dev_grid.{name} must be a non-empty list")
        if len({(type(item).__name__, repr(item)) for item in values}) != len(values):
            _fail(source, f"evaluation.dev_grid.{name} must not contain duplicates")
    for value in grid["ts_scale"]:
        if _finite_number(value, "evaluation.dev_grid.ts_scale[]", source) <= 0.0:
            _fail(source, "evaluation.dev_grid.ts_scale values must be positive")
    for value in grid["ell"]:
        _positive_int(value, "evaluation.dev_grid.ell[]", source, allow_zero=True)
    for value in grid["position_cap"]:
        if value not in {"none", 3, 6} or type(value) not in (str, int):
            _fail(source, "evaluation.dev_grid.position_cap values must be none, 3, or 6")
    for value in grid["prior_tempering"]:
        tempering = _finite_number(value, "evaluation.dev_grid.prior_tempering[]", source)
        if not 0.0 < tempering <= 1.0:
            _fail(source, "evaluation.dev_grid.prior_tempering values must be in (0, 1]")
    defaults = config["strategy_defaults"]
    for name in _DEV_GRID_KEYS:
        if defaults[name] not in grid[name]:
            _fail(source, f"evaluation.dev_grid.{name} must contain its registered default")
    minimum_configs = 1 + sum(len(grid[name]) - 1 for name in _DEV_GRID_KEYS)
    maximum_configs = minimum_configs + 1
    if evaluation["dev_config_count"] != maximum_configs or maximum_configs > 10:
        _fail(source, "evaluation.dev_config_count must equal the one-at-a-time grid plus one combined config (maximum 10)")
    config["evaluation"] = evaluation


def load_v2_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read and strictly validate the v2 YAML configuration."""
    config_path = Path(path) if path is not None else Path(__file__).resolve().parents[4] / "configs" / "loop_v2.yaml"
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise V2ConfigError(f"{config_path}: could not read config: {exc}") from exc
    except yaml.YAMLError as exc:
        raise V2ConfigError(f"{config_path}: invalid YAML: {exc}") from exc
    return validate_v2_config(raw, source=str(config_path))
