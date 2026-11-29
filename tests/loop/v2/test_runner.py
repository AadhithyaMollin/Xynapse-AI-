from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from xynapse.loop.v2.runner import CheckpointError, run_checkpointed_blocks


def _fixture_block(block: dict[str, int]) -> dict[str, int | str]:
    return {"value": block["left"] * 7 + block["right"], "block_id": block["block_id"]}


def test_serial_parallel_and_resumed_checkpoints_are_byte_identical(tmp_path: Path) -> None:
    serial_dir = tmp_path / "serial"
    parallel_dir = tmp_path / "parallel"
    blocks = [
        {"block_id": f"block-{index}", "left": index, "right": 11 - index}
        for index in range(5)
    ]
    provenance = {"dataset_sha256": "a" * 64, "config_sha256": "b" * 64}
    serial = run_checkpointed_blocks(
        blocks, _fixture_block, checkpoint_dir=serial_dir,
        provenance=provenance, max_workers=1,
    )
    parallel_workers = min(2, max((os.cpu_count() or 1) - 2, 1))
    parallel = run_checkpointed_blocks(
        blocks, _fixture_block, checkpoint_dir=parallel_dir,
        provenance=provenance, max_workers=parallel_workers,
    )
    assert [result.result for result in serial] == [result.result for result in parallel]
    for left, right in zip(serial, parallel, strict=True):
        assert Path(left.checkpoint_path).read_bytes() == Path(right.checkpoint_path).read_bytes()
    resumed = run_checkpointed_blocks(
        blocks, _fixture_block, checkpoint_dir=serial_dir,
        provenance=provenance, max_workers=1,
    )
    assert all(result.resumed for result in resumed)
    assert [Path(item.checkpoint_path).read_bytes() for item in serial] == [
        Path(item.checkpoint_path).read_bytes() for item in resumed
    ]


def test_checkpoint_rejects_changed_provenance_or_block(tmp_path: Path) -> None:
    blocks = [{"block_id": "one", "left": 1, "right": 2}]
    checkpoint_dir = tmp_path / "checkpoints"
    run_checkpointed_blocks(
        blocks, _fixture_block, checkpoint_dir=checkpoint_dir,
        provenance={"dataset_sha256": "c" * 64},
    )
    with pytest.raises(CheckpointError, match="provenance"):
        run_checkpointed_blocks(
            blocks, _fixture_block, checkpoint_dir=checkpoint_dir,
            provenance={"dataset_sha256": "d" * 64},
        )
    changed = [{"block_id": "one", "left": 9, "right": 2}]
    with pytest.raises(CheckpointError, match="block payload"):
        run_checkpointed_blocks(
            changed, _fixture_block, checkpoint_dir=checkpoint_dir,
            provenance={"dataset_sha256": "c" * 64},
        )


def test_checkpoint_detects_corrupt_json_and_worker_limit(tmp_path: Path) -> None:
    blocks = [{"block_id": "one", "left": 1, "right": 2}]
    checkpoint_dir = tmp_path / "checkpoints"
    results = run_checkpointed_blocks(
        blocks, _fixture_block, checkpoint_dir=checkpoint_dir,
        provenance={"dataset_sha256": "e" * 64},
    )
    Path(results[0].checkpoint_path).write_text("not-json", encoding="utf-8")
    with pytest.raises(CheckpointError, match="unreadable"):
        run_checkpointed_blocks(
            blocks, _fixture_block, checkpoint_dir=checkpoint_dir,
            provenance={"dataset_sha256": "e" * 64},
        )
    worker_limit = max((os.cpu_count() or 1) - 2, 1)
    with pytest.raises(CheckpointError, match="cores-minus-two"):
        run_checkpointed_blocks(
            [], _fixture_block, checkpoint_dir=checkpoint_dir,
            provenance={"dataset_sha256": "e" * 64}, max_workers=worker_limit + 1,
        )
