from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from scripts import loop_evaluate_test as evaluator
from xynapse.loop.config import load_config
from .synthetic import make_synthetic_assay


def _episode_test_inputs() -> tuple[Any, dict[tuple[str, str], Any], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    config = copy.deepcopy(load_config())
    config.update({"rounds": 2, "batch_size": 3, "bootstrap_B": 32})
    assay = make_synthetic_assay(20261129, sequence_length=12, assay_id="TEST-EPISODE-CHECKPOINT")
    identity = (assay.target, assay.assay_id)
    common = {
        "split": "test",
        "prereg_commit": "fixture-preregistration",
        "config_hash": "fixture-config-hash",
        "frozen_loop_params_sha256": "fixture-frozen-hash",
        "git_sha": "fixture-git-sha",
        "working_tree_dirty": False,
        "source_tree_sha256": "fixture-source-hash",
    }
    tasks = [
        {
            "protein_id": assay.assay_id,
            "target": assay.target,
            "assay_id": assay.assay_id,
            "condition": condition,
            "strategy": "adaptive_full",
            "seed": 20261129,
            "objective": "maximize",
            "variance_inflation": 1.0,
            "common_metadata": common,
        }
        for condition in ("as_is", "sign_flipped")
    ]
    return assay, {identity: assay}, {assay.target: config}, tasks


def test_test_episode_serial_parallel_payloads_are_byte_identical() -> None:
    assay, assays, configs, tasks = _episode_test_inputs()
    serial, parallel = evaluator.serial_parallel_episode_bytes(assays, configs, tasks, workers=2)
    assert serial == parallel
    assert all(json.loads(payload)["data_origin"] == "SYNTHETIC" for payload in serial)
    assert all(json.loads(payload)["dataset_ids"] == [] for payload in serial)
    assert all(json.loads(payload)["episode"]["data_origin"] == "SYNTHETIC" for payload in serial)
    assert all(json.loads(payload)["episode"]["assay_id"] == assay.assay_id for payload in parallel)


def test_episode_checkpoints_resume_without_recomputing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _assay, assays, configs, tasks = _episode_test_inputs()
    checkpoint_dir = tmp_path / "test-checkpoints"
    first = evaluator._run_episode_tasks(
        assays, configs, tasks, checkpoint_dir=checkpoint_dir, workers=1
    )
    checkpoint_files = sorted(checkpoint_dir.glob("*.json"))
    assert len(checkpoint_files) == len(tasks)

    def unexpected_recompute(_task: dict[str, Any]) -> str:
        raise AssertionError("validated checkpoints should be reused without recomputation")

    monkeypatch.setattr(evaluator, "_episode_worker", unexpected_recompute)
    resumed = evaluator._run_episode_tasks(
        assays, configs, tasks, checkpoint_dir=checkpoint_dir, workers=1
    )
    assert resumed == first


def test_episode_checkpoint_rejects_changed_registered_metadata(tmp_path: Path) -> None:
    _assay, assays, configs, tasks = _episode_test_inputs()
    checkpoint_dir = tmp_path / "test-checkpoints"
    evaluator._run_episode_tasks(assays, configs, tasks[:1], checkpoint_dir=checkpoint_dir, workers=1)
    checkpoint_path = evaluator._episode_checkpoint_path(checkpoint_dir, tasks[0])
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    payload["checkpoint"]["config_hash"] = "different-config"
    checkpoint_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(evaluator.TestEvaluationError, match="metadata differs"):
        evaluator._run_episode_tasks(
            assays, configs, tasks[:1], checkpoint_dir=checkpoint_dir, workers=1
        )
