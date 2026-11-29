"""Strict loader for the Lab Loop's versioned defaults."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a Lab Loop config is malformed or outside its contract."""


_TOP_KEYS = {
    "seed_base",
    "batch_size",
    "rounds",
    "top_q",
    "ucb_beta",
    "explore_frac",
    "max_per_position",
    "min_labels_for_evidence_fit",
    "min_labels_for_direction",
    "bootstrap_B",
    "interval_nominal",
    "n_seeds_full",
    "n_seeds_quick",
    "dev_grid",
    "default_prior",
    "proteins",
}
_GRID_KEYS = {"ucb_beta", "explore_frac", "max_per_position"}
_PRIOR_KEYS = {"tau_A", "tau_R", "sigma2"}
_PROTEINS_KEYS = {"benchmark", "case_studies"}
_PROTEIN_ENTRY_KEYS = {"protein_id", "target", "assay_id", "split", "objective"}

def _fail(source: str, message: str) -> None:
    raise ConfigError(f"{source}: {message}")


def _keys(value: dict[str, Any], expected: set[str], required: set[str], source: str) -> None:
    unknown = sorted(set(value) - expected)
    missing = sorted(required - set(value))
    if unknown:
        _fail(source, f"unknown keys: {unknown}")
    if missing:
        _fail(source, f"missing keys: {missing}")


def _validate_protein_entries(
    entries: object, name: str, source: str, allowed_splits: set[str]
) -> None:
    if not isinstance(entries, list) or not entries:
        _fail(source, f"proteins.{name} must be a non-empty list")
    seen: set[tuple[str, str, str]] = set()
    for index, entry in enumerate(entries):
        entry_source = f"{source}.proteins.{name}[{index}]"
        if not isinstance(entry, dict):
            _fail(entry_source, f"entry must be a mapping, got {type(entry).__name__}")
        _keys(entry, _PROTEIN_ENTRY_KEYS, _PROTEIN_ENTRY_KEYS, entry_source)
        for field in ("protein_id", "target", "assay_id", "split", "objective"):
            if not isinstance(entry[field], str) or not entry[field].strip():
                _fail(entry_source, f"{field} must be a non-empty string")
        if entry["target"] not in {"function", "stability"}:
            _fail(entry_source, f"target must be 'function' or 'stability', got {entry['target']!r}")
        if entry["split"] not in allowed_splits:
            _fail(entry_source, f"split must be one of {sorted(allowed_splits)}, got {entry['split']!r}")
        if entry["objective"] not in {"maximize", "minimize"}:
            _fail(entry_source, f"objective must be 'maximize' or 'minimize', got {entry['objective']!r}")
        key = (entry["protein_id"], entry["target"], entry["assay_id"])
        if key in seen:
            _fail(entry_source, f"duplicate protein/target/assay assignment {key}")
        seen.add(key)


def _number(value: object, name: str, source: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        _fail(source, f"{name} must be a finite number, got {value!r}")
    return float(value)


def _positive_int(value: object, name: str, source: str, *, allow_zero: bool = False) -> None:
    if type(value) is not int or value < (0 if allow_zero else 1):
        qualifier = "non-negative" if allow_zero else "positive"
        _fail(source, f"{name} must be a {qualifier} integer, got {value!r}")


def validate_config(raw: object, *, source: str = "<mapping>") -> dict[str, Any]:
    """Validate and return a plain config mapping; unknown keys are rejected."""
    if not isinstance(raw, dict):
        _fail(source, f"top-level YAML value must be a mapping, got {type(raw).__name__}")
    config = dict(raw)
    _keys(config, _TOP_KEYS, _TOP_KEYS, source)

    _positive_int(config["seed_base"], "seed_base", source, allow_zero=True)
    _positive_int(config["batch_size"], "batch_size", source)
    _positive_int(config["rounds"], "rounds", source)
    _positive_int(config["max_per_position"], "max_per_position", source)
    _positive_int(config["min_labels_for_evidence_fit"], "min_labels_for_evidence_fit", source)
    _positive_int(config["min_labels_for_direction"], "min_labels_for_direction", source)
    _positive_int(config["bootstrap_B"], "bootstrap_B", source)
    _positive_int(config["n_seeds_full"], "n_seeds_full", source)
    _positive_int(config["n_seeds_quick"], "n_seeds_quick", source)

    top_q = _number(config["top_q"], "top_q", source)
    if not 0.0 < top_q < 1.0:
        _fail(source, f"top_q must be strictly between 0 and 1, got {top_q}")
    beta = _number(config["ucb_beta"], "ucb_beta", source)
    if beta < 0:
        _fail(source, f"ucb_beta must be non-negative, got {beta}")
    explore = _number(config["explore_frac"], "explore_frac", source)
    if not 0.0 <= explore <= 1.0:
        _fail(source, f"explore_frac must be in [0, 1], got {explore}")
    nominal = _number(config["interval_nominal"], "interval_nominal", source)
    if not 0.0 < nominal < 1.0:
        _fail(source, f"interval_nominal must be strictly between 0 and 1, got {nominal}")

    grid = config["dev_grid"]
    if not isinstance(grid, dict):
        _fail(source, "dev_grid must be a mapping")
    _keys(grid, _GRID_KEYS, _GRID_KEYS, f"{source}.dev_grid")
    for key in ("ucb_beta", "explore_frac", "max_per_position"):
        if not isinstance(grid[key], list) or not grid[key]:
            _fail(source, f"dev_grid.{key} must be a non-empty list")
    for value in grid["ucb_beta"]:
        if _number(value, "dev_grid.ucb_beta[]", source) < 0:
            _fail(source, f"dev_grid.ucb_beta values must be non-negative, got {value!r}")
    for value in grid["explore_frac"]:
        numeric = _number(value, "dev_grid.explore_frac[]", source)
        if not 0.0 <= numeric <= 1.0:
            _fail(source, f"dev_grid.explore_frac values must be in [0, 1], got {numeric}")
    if not isinstance(grid["max_per_position"], list) or not grid["max_per_position"]:
        _fail(source, "dev_grid.max_per_position must be a non-empty list")
    for value in grid["max_per_position"]:
        _positive_int(value, "dev_grid.max_per_position[]", source)
    prior = config["default_prior"]
    if not isinstance(prior, dict):
        _fail(source, "default_prior must be a mapping")
    _keys(prior, _PRIOR_KEYS, _PRIOR_KEYS, f"{source}.default_prior")
    for key in sorted(_PRIOR_KEYS):
        if _number(prior[key], f"default_prior.{key}", source) <= 0:
            _fail(source, f"default_prior.{key} must be strictly positive, got {prior[key]!r}")
    if float(prior["tau_A"]) >= float(prior["tau_R"]):
        _fail(source, "default_prior.tau_A must be smaller than default_prior.tau_R")

    proteins = config["proteins"]
    if not isinstance(proteins, dict):
        _fail(source, "proteins must be a mapping")
    _keys(proteins, _PROTEINS_KEYS, _PROTEINS_KEYS, f"{source}.proteins")
    _validate_protein_entries(proteins["benchmark"], "benchmark", source, {"dev", "test"})
    _validate_protein_entries(proteins["case_studies"], "case_studies", source, {"demo_only"})

    return config


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read and validate a YAML config, reporting its source path on errors."""
    config_path = Path(path) if path is not None else Path(__file__).resolve().parents[3] / "configs" / "loop.yaml"
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"{config_path}: could not read config: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{config_path}: invalid YAML: {exc}") from exc
    return validate_config(raw, source=str(config_path))
