#!/usr/bin/env python3
"""Run deterministic synthetic Lab Loop episodes and aggregate registered metrics."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xynapse.loop.acquire import STRATEGY_REGISTRY
from xynapse.loop.config import load_config
from xynapse.loop.metrics import aggregate_episode_metrics
from xynapse.loop.sim import SimulationError, simulate_episode
from xynapse.loop.synthetic import make_synthetic_assay


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_tree_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted((ROOT / "src" / "xynapse" / "loop").glob("*.py")):
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _git_metadata() -> tuple[str, bool]:
    try:
        git_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", "src/xynapse/loop", "configs/loop.yaml",
             "scripts/run_loop_benchmark.py"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"could not record benchmark git provenance: {exc}") from exc
    return git_sha, bool(status)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")


def _assays(config: dict[str, Any], count: int):
    synthetic = config["synthetic"]
    generated = []
    for index in range(count):
        target = "stability" if index % 2 == 0 else "function"
        inverted = index % 2 == 1
        assay_id = f"SYNTH-{target.upper()}-{index:02d}"
        assay_seed = int(config["seed_base"] + index * synthetic["assay_seed_stride"])
        generated.append(make_synthetic_assay(
            assay_seed,
            sequence_length=int(synthetic["sequence_length"]),
            assay_id=assay_id,
            target=target,
            inverted=inverted,
            config=config,
        ))
    return generated


def run_benchmark(*, data: str, mode: str, out: Path) -> dict[str, Any]:
    if data != "synthetic":
        raise RuntimeError(
            "real-data benchmarking is unavailable in the verified Tier-C environment; "
            "use --data synthetic or follow docs/loop/RUN_REAL_BENCHMARK.md when verified data is available"
        )
    config = load_config()
    mode_key = "n_seeds_quick" if mode == "quick" else "n_seeds_full"
    assay_count_key = "quick_assays" if mode == "quick" else "full_assays"
    n_seeds = int(config[mode_key])
    assay_count = int(config["synthetic"][assay_count_key])
    config_path = ROOT / "configs" / "loop.yaml"
    config_hash = _sha256(config_path)
    git_sha, working_tree_dirty = _git_metadata()
    source_hash = _source_tree_hash()
    strategies = sorted(STRATEGY_REGISTRY)
    generated_assays = _assays(config, assay_count)
    episodes: list[dict[str, Any]] = []
    episode_directory = out / "episodes"

    for assay in generated_assays:
        for condition in ("as_is", "sign_flipped"):
            for strategy in strategies:
                for seed_offset in range(n_seeds):
                    seed = int(config["seed_base"] + seed_offset)
                    episode = simulate_episode(
                        assay, strategy, config, seed=seed, condition=condition,
                    )
                    episode.update({
                        "config_hash": config_hash,
                        "git_sha": git_sha,
                        "working_tree_dirty": working_tree_dirty,
                        "source_tree_sha256": source_hash,
                    })
                    file_name = (
                        f"{assay.assay_id}__{condition}__{strategy}__seed-{seed}.json"
                    )
                    _write_json(episode_directory / file_name, episode)
                    episodes.append(episode)

    aggregate = aggregate_episode_metrics(
        episodes,
        bootstrap_B=int(config["bootstrap_B"]),
        seed=int(config["seed_base"]),
    )
    payload: dict[str, Any] = {
        "data_origin": "SYNTHETIC",
        "banner": "SYNTHETIC — NOT REAL DATA",
        "dataset_id": "synthetic_generator_v1",
        "mode": mode,
        "config_hash": config_hash,
        "git_sha": git_sha,
        "working_tree_dirty": working_tree_dirty,
        "source_tree_sha256": source_hash,
        "seed_base": int(config["seed_base"]),
        "n_seeds": n_seeds,
        "assay_ids": [assay.assay_id for assay in generated_assays],
        "strategy_names": strategies,
        "primary_metric": "EF@B",
        "aggregate": aggregate,
        "episode_count": len(episodes),
    }
    _write_json(out / "aggregated.json", payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=("synthetic", "real"), default="synthetic")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--quick", action="store_true", help="run configured quick seed/assay counts")
    mode_group.add_argument("--full", action="store_true", help="run configured full seed/assay counts")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "loop")
    args = parser.parse_args()
    mode = "quick" if args.quick else "full"
    try:
        payload = run_benchmark(data=args.data, mode=mode, out=args.out)
    except (RuntimeError, SimulationError, ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "data_origin": payload["data_origin"],
        "banner": payload["banner"],
        "aggregated_json": str(args.out / "aggregated.json"),
        "episode_count": payload["episode_count"],
        "config_hash": payload["config_hash"],
        "git_sha": payload["git_sha"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
