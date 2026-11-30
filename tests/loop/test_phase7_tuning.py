from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import run_loop_benchmark as benchmark
from scripts.loop_tune_dev import (
    DevTuningError,
    _grid,
    _select_parameters,
    serial_parallel_block_bytes,
)
from xynapse.loop.config import load_config
from .synthetic import make_synthetic_assay


def test_dev_tuning_uses_per_assay_score_and_registered_default_ties() -> None:
    defaults = {"ucb_beta": 1.0, "explore_frac": 0.25, "max_per_position": 2}
    rows = [
        {
            "parameters": {"ucb_beta": 2.0, "explore_frac": 0.4, "max_per_position": 3},
            "mean_dev_ef": 1.5,
            "per_assay": [],
        },
        {
            "parameters": {"ucb_beta": 1.0, "explore_frac": 0.2, "max_per_position": 2},
            "mean_dev_ef": 1.5,
            "per_assay": [],
        },
        {
            "parameters": {"ucb_beta": 0.0, "explore_frac": 0.0, "max_per_position": 1},
            "mean_dev_ef": 1.4,
            "per_assay": [],
        },
    ]
    assert _select_parameters(rows, defaults) is rows[1]


def test_dev_tuning_rejects_empty_grid_results() -> None:
    with pytest.raises(DevTuningError, match="no dev-grid evaluations"):
        _select_parameters([], {"ucb_beta": 1.0, "explore_frac": 0.25, "max_per_position": 2})


def test_serial_and_parallel_dev_blocks_are_byte_identical() -> None:
    config = load_config()
    assay = make_synthetic_assay(20261129, sequence_length=20, assay_id="SERIAL-PARALLEL-PROOF")
    assignment = {
        "protein_id": assay.assay_id,
        "target": assay.target,
        "assay_id": assay.assay_id,
        "split": "dev",
        "objective": "maximize",
    }
    seeds = [int(config["seed_base"]), int(config["seed_base"] + 1)]
    tasks = [
        (assay, assignment, parameters, config, seeds, setting_index)
        for setting_index, parameters in enumerate(_grid(config)[:2])
    ]
    serial, parallel = serial_parallel_block_bytes(tasks, workers=2)
    assert serial == parallel


def test_test_parameters_require_an_unchanged_committed_real_freeze(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(benchmark, "ROOT", tmp_path)
    frozen_path = tmp_path / "reports/loop/frozen_loop_params.json"
    frozen_path.parent.mkdir(parents=True)
    payload = {
        "data_origin": "REAL",
        "split": "dev",
        "dataset_ids": ["stability-dev"],
        "dataset_checksums": {"labels": "a" * 64},
        "config_hash": "config-sha",
        "prereg_commit": "prereg-sha",
        "selection": {
            "stability": {
                "parameters": {"ucb_beta": 1.0, "explore_frac": 0.2, "max_per_position": 2},
                "variance_inflation": 1.25,
            }
        },
    }
    frozen_path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    committed_text = frozen_path.read_text(encoding="utf-8")
    monkeypatch.setattr(benchmark, "_git_show", lambda commit, path: committed_text)
    config = {
        "dev_grid": {
            "ucb_beta": [0.0, 1.0],
            "explore_frac": [0.0, 0.2, 0.4],
            "max_per_position": [1, 2, 3],
        },
        "proteins": {"benchmark": [{"assay_id": "stability-dev", "split": "dev"}]},
    }
    params, inflation, digest = benchmark._load_committed_frozen_params(
        frozen_path,
        target="stability",
        prereg_commit="prereg-sha",
        config_hash="config-sha",
        config=config,
    )
    assert params == {"ucb_beta": 1.0, "explore_frac": 0.2, "max_per_position": 2}
    assert inflation == 1.25
    assert digest


def test_test_parameters_reject_unregistered_grid_choice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(benchmark, "ROOT", tmp_path)
    frozen_path = tmp_path / "reports/loop/frozen_loop_params.json"
    frozen_path.parent.mkdir(parents=True)
    payload = {
        "data_origin": "REAL",
        "split": "dev",
        "dataset_ids": ["function-dev"],
        "dataset_checksums": {"labels": "b" * 64},
        "config_hash": "config-sha",
        "prereg_commit": "prereg-sha",
        "selection": {
            "function": {
                "parameters": {"ucb_beta": 99.0, "explore_frac": 0.2, "max_per_position": 2},
                "variance_inflation": 1.0,
            }
        },
    }
    frozen_path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    monkeypatch.setattr(benchmark, "_git_show", lambda commit, path: frozen_path.read_text(encoding="utf-8"))
    with pytest.raises(benchmark.RealBenchmarkError, match="outside the registered dev_grid"):
        benchmark._load_committed_frozen_params(
            frozen_path,
            target="function",
            prereg_commit="prereg-sha",
            config_hash="config-sha",
            config={
                "dev_grid": {
                    "ucb_beta": [0.0, 1.0],
                    "explore_frac": [0.0, 0.2, 0.4],
                    "max_per_position": [1, 2, 3],
                },
                "proteins": {"benchmark": [{"assay_id": "function-dev", "split": "dev"}]},
            },
        )
