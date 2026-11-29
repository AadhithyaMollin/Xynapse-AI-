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
}
_EM_KEYS = {"max_iter", "tol"}
_STRATEGY_KEYS = {"ts_scale", "ell", "position_cap", "prior_tempering", "ucb_beta", "no_meta_tau_P"}


def _fail(source: str, message: str) -> NoReturn:
    raise V2ConfigError(f"{source}: {message}")


def _mapping(value: object, name: str, source: str, expected: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(source, f"{name} must be a mapping")
    mapping = cast(dict[str, Any], value)
    if any(not isinstance(key, str) for key in mapping):
        _fail(source, f"{name} keys must be strings")
    unknown = sorted(set(mapping) - expected)
    missing = sorted(expected - set(mapping))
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
    config = _mapping(raw, "config", source, _TOP_KEYS)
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
    return config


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
