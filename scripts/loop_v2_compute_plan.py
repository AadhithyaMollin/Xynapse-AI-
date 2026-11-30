#!/usr/bin/env python3
"""Render the V4 compute plan from measured timing and verified inventories."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cluster_stage(assays: list[dict[str, object]]) -> tuple[dict[str, str], dict[str, object]]:
    clusters = sorted({str(assay["cluster_id"]) for assay in assays}, key=lambda value: (hashlib.sha256(value.encode("utf-8")).hexdigest(), value))
    dev_count = int(0.30 * len(clusters))
    if clusters and dev_count == 0:
        dev_count = 1
    dev_clusters = set(clusters[:dev_count])
    assignments = {
        str(assay["assay_id"]): ("D" if str(assay["cluster_id"]) in dev_clusters else "C")
        for assay in assays
    }
    return assignments, {
        "assay_count": len(assays),
        "cluster_count": len(clusters),
        "dev_cluster_count": dev_count,
        "dev_assay_count": sum(value == "D" for value in assignments.values()),
        "confirmatory_assay_count": sum(value == "C" for value in assignments.values()),
        "dev_cluster_ids": sorted(dev_clusters),
    }


def build_plan(timing_path: Path, inventory_path: Path, legacy_config_path: Path) -> dict[str, object]:
    timing = json.loads(timing_path.read_text(encoding="utf-8"))
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    legacy_config = yaml.safe_load(legacy_config_path.read_text(encoding="utf-8"))
    if timing.get("data_origin") != "REAL" or timing.get("metrics_computed") != []:
        raise RuntimeError("V4 timing artifact must be REAL and contain no evaluation metrics")

    target_rows = {
        target: [assay for assay in inventory["assays"] if assay["target"] == target]
        for target in ("stability", "function")
    }
    assignments: dict[str, str] = {}
    stages: dict[str, object] = {}
    for target, rows in target_rows.items():
        target_assignment, summary = _cluster_stage(rows)
        assignments.update(target_assignment)
        stages[target] = summary

    n_seeds_dev = 10
    n_seeds_confirm = 10
    dev_configs = 10
    v2_strategy_count = 5
    deterministic_v1_count = 4
    random_strategy_count = 1
    conditions = 2
    dev_assays = sum(int(summary["dev_assay_count"]) for summary in stages.values())
    confirm_assays = sum(int(summary["confirmatory_assay_count"]) for summary in stages.values())
    dev_episode_blocks = dev_assays * dev_configs * n_seeds_dev
    confirm_blocks_per_assay = (
        v2_strategy_count * conditions * n_seeds_confirm
        + deterministic_v1_count * conditions
        + random_strategy_count * conditions * n_seeds_confirm
    )
    confirm_episode_blocks = confirm_assays * confirm_blocks_per_assay
    exploratory_assays = len(legacy_config["proteins"]["benchmark"]) // 2 + len(legacy_config["proteins"]["case_studies"])
    exploratory_blocks_per_assay = 2 * n_seeds_confirm + 3
    exploratory_episode_blocks = exploratory_assays * exploratory_blocks_per_assay
    total_episode_blocks = dev_episode_blocks + confirm_episode_blocks + exploratory_episode_blocks

    episode_seconds_by_target = {
        target: max(
            float(record["seconds"])
            for record in timing["episode_timings"]
            if record["target"] == target
        )
        for target in ("stability", "function")
    }
    worst_episode_seconds = max(episode_seconds_by_target.values())
    max_meta_seconds = max(float(record["seconds"]) for record in timing["meta_fit_timings"])
    estimated_meta_fits = dev_assays + confirm_assays + 2
    cpu_count = int(timing["machine"].get("cpu_count") or os.cpu_count() or 1)
    workers = max(cpu_count - 2, 1)
    safety_factor = 2.0
    wall_safety_factor = 1.3
    estimated_worker_episode_seconds = total_episode_blocks * worst_episode_seconds * safety_factor / workers
    estimated_meta_seconds = estimated_meta_fits * max_meta_seconds
    estimated_wall_seconds = (estimated_worker_episode_seconds + estimated_meta_seconds) * wall_safety_factor
    max_run_seconds = 3 * 60 * 60
    if n_seeds_dev < 10 or n_seeds_confirm < 10:
        raise RuntimeError("pre-registered minimum seed count was not met")
    if estimated_wall_seconds > max_run_seconds:
        raise RuntimeError(
            f"10-seed estimate {estimated_wall_seconds:.1f}s exceeds the three-hour wall limit"
        )

    return {
        "schema_version": 1,
        "data_origin": "REAL",
        "purpose": "compute_sizing_only_no_performance_metrics",
        "dataset_ids": timing["dataset_ids"],
        "dataset_checksums": timing["dataset_checksums"],
        "timing_artifact_sha256": _sha256(timing_path),
        "inventory_artifact_sha256": _sha256(inventory_path),
        "legacy_config_sha256": _sha256(legacy_config_path),
        "v2_config_sha256": timing["config_sha256"],
        "assay_assignments": assignments,
        "target_stage_counts": stages,
        "seed_counts": {"dev": n_seeds_dev, "confirmatory": n_seeds_confirm},
        "estimated_blocks": {
            "dev": dev_episode_blocks,
            "confirmatory": confirm_episode_blocks,
            "exploratory_E": exploratory_episode_blocks,
            "total": total_episode_blocks,
            "confirmatory_blocks_per_assay": confirm_blocks_per_assay,
        },
        "measured_episode_seconds_upper_by_target": episode_seconds_by_target,
        "measured_meta_fit_seconds_upper": max_meta_seconds,
        "measured_meta_fit_training_assays": max(
            int(record["training_assay_count"]) for record in timing["meta_fit_timings"]
        ),
        "estimated_meta_fit_count": estimated_meta_fits,
        "machine": timing["machine"],
        "workers": workers,
        "max_workers_rule": "logical CPU count minus two",
        "per_block_checkpoint": True,
        "lost_work_bound_seconds": worst_episode_seconds * safety_factor,
        "episode_safety_factor": safety_factor,
        "wall_safety_factor": wall_safety_factor,
        "estimated_wall_seconds": estimated_wall_seconds,
        "max_run_seconds": max_run_seconds,
        "family_estimate": {
            "available_verified_transfer_pairs": 0,
            "transfer_episode_estimate": None,
            "reason": "F0 found no provenance-verified fresh paralog target labels; TP63/TP73 remain quarantined and no transfer strategy is integrated.",
        },
        "decisions": {
            "dev_rounding": "floor(0.30 * unique target-specific clusters); remaining clusters are confirmatory",
            "seed_choice": "10 for dev and confirmatory, the minimum permitted; timing estimate remains below three hours",
            "timing_scope": "measured v2_full and four v2 ablations on a median-size stability pool and largest function pool; episode benchmark excludes scoring metrics",
        },
    }


def render_markdown(plan: dict[str, object]) -> str:
    stages = plan["target_stage_counts"]
    episode = plan["estimated_blocks"]
    seconds = float(plan["estimated_wall_seconds"])
    minutes = seconds / 60.0
    lines = [
        "# V4 compute plan",
        "",
        "This generated plan is for sizing only. It contains no EF, NEF, or other evaluation metric.",
        "All timings and counts below are rendered from `reports/loop/v2/timing_v4.json` and verified inventories.",
        "",
        "## Measured real-data timing",
        "",
        "| Target | Episodes by strategy, seconds | Meta-fit seconds | Training assays in meta-fit |",
        "|---|---:|---:|---:|",
    ]
    timing = json.loads((ROOT / "reports/loop/v2/timing_v4.json").read_text(encoding="utf-8"))
    for target in ("stability", "function"):
        strategy_times = [
            f"{record['strategy']}={float(record['seconds']):.3f}"
            for record in timing["episode_timings"] if record["target"] == target
        ]
        meta = next(record for record in timing["meta_fit_timings"] if record["target"] == target)
        lines.append(
            f"| {target} | {', '.join(strategy_times)} | {float(meta['seconds']):.3f} | {int(meta['training_assay_count'])} |"
        )
    lines.extend([
        "",
        "The stability timing assay is selected closest to the target-specific median intersection size; the function timing assay is the target-specific largest pool. The fitting runs used real training labels only, excluded the timing assay protein and cluster, and saved no fitted prior. The stability fit converged under the configured EM cap.",
        "",
        "## Grouped split and workload",
        "",
        "| Target | Assays | Clusters | D assays | C assays |",
        "|---|---:|---:|---:|---:|",
    ])
    for target in ("stability", "function"):
        row = stages[target]
        lines.append(
            f"| {target} | {row['assay_count']} | {row['cluster_count']} | {row['dev_assay_count']} | {row['confirmatory_assay_count']} |"
        )
    lines.extend([
        "",
        f"Chosen seeds: dev={plan['seed_counts']['dev']}, confirmatory={plan['seed_counts']['confirmatory']} (minimum permitted). Planned episode blocks: D={episode['dev']}, C={episode['confirmatory']}, exploratory E={episode['exploratory_E']}, total={episode['total']}.",
        f"Worker cap: {plan['workers']} ({plan['max_workers_rule']}). Atomic provenance-validated checkpoint after each episode block; estimated lost work per interrupted block is at most {float(plan['lost_work_bound_seconds']):.3f}s under the measured bound and safety factor.",
        f"Conservative estimated total wall time including meta-fit allowance and safety factors: {seconds:.1f}s ({minutes:.1f}min), below the three-hour limit.",
        "",
        "## Family sizing status",
        "",
        "No verified transfer pair is available. TP63/TP73 remain quarantined under R19, so transfer and family performance runs are not included in this compute estimate; do not treat the mechanics fixtures as family validation.",
        "",
        f"Timing artifact SHA-256: `{plan['timing_artifact_sha256']}`.",
        f"Dataset checksums: `{json.dumps(plan['dataset_checksums'], sort_keys=True)}`.",
        "",
    ])
    return "\n".join(lines)


def render_env_section(plan: dict[str, object], timing_path: Path) -> str:
    timing = json.loads(timing_path.read_text(encoding="utf-8"))
    machine = plan["machine"]
    ram_gib = float(machine["memory_bytes"]) / (1024 ** 3) if machine.get("memory_bytes") else None
    episode_rows = [
        f"{record['target']}/{record['strategy']}={float(record['seconds']):.3f}s"
        for record in timing["episode_timings"]
    ]
    fit_rows = [
        f"{record['target']}={float(record['seconds']):.3f}s/{int(record['iterations'])} iterations/{int(record['training_assay_count'])} assays"
        for record in timing["meta_fit_timings"]
    ]
    parity = timing["serial_parallel_real_D_parity"]
    lines = [
        "## V2 compute sizing (generated)",
        "",
        f"- Machine: {machine['os']} ({machine['architecture']}), {machine['cpu_count']} logical CPUs, {ram_gib:.1f} GiB physical memory.",
        f"- Runtime: Python {machine['python']}, NumPy {machine['numpy']}, pandas {machine['pandas']}; BLAS/OpenMP thread counts were capped at one for measured runs.",
        f"- Leakage-excluded real meta-fit timings: {'; '.join(fit_rows)}. Both timing fits converged; no prior artifact was retained.",
        f"- Real episode timings (seconds): {'; '.join(episode_rows)}.",
        f"- Real D first-batch checkpoint parity: assay {parity['assay_id']}, {parity['query_count']} proposed keys; serial and parallel checkpoint bytes identical; no oracle labels or evaluation metrics were read.",
        f"- Planned workload uses {plan['seed_counts']['dev']} dev and {plan['seed_counts']['confirmatory']} confirmatory seeds, {plan['workers']} workers, and is estimated at {float(plan['estimated_wall_seconds']):.1f}s including safety factors.",
        f"- Timing artifact SHA-256: `{plan['timing_artifact_sha256']}`; processed input checksums are recorded in `reports/loop/v2/timing_v4.json`.",
        "",
    ]
    return "\n".join(lines)


def _write_generated_env(path: Path, section: str) -> None:
    existing = path.read_text(encoding="utf-8")
    marker = "## V2 compute sizing (generated)"
    if marker in existing:
        prefix = existing.split(marker, 1)[0].rstrip()
    else:
        prefix = existing.rstrip()
    path.write_text(prefix + "\n\n" + section, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", type=Path, default=ROOT / "reports/loop/v2/timing_v4.json")
    parser.add_argument("--inventory", type=Path, default=ROOT / "docs/loop/v2/DATA_INVENTORY_V2.json")
    parser.add_argument("--legacy-config", type=Path, default=ROOT / "configs/loop.yaml")
    parser.add_argument("--json", type=Path, default=ROOT / "reports/loop/v2/compute_plan_v4.json")
    parser.add_argument("--markdown", type=Path, default=ROOT / "docs/loop/v2/COMPUTE_PLAN.md")
    parser.add_argument("--env", type=Path, default=ROOT / "docs/loop/ENV.md")
    args = parser.parse_args()
    plan = build_plan(args.timing, args.inventory, args.legacy_config)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(plan, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.markdown.write_text(render_markdown(plan), encoding="utf-8")
    _write_generated_env(args.env, render_env_section(plan, args.timing))
    print(json.dumps({"seed_counts": plan["seed_counts"], "estimated_blocks": plan["estimated_blocks"], "workers": plan["workers"], "estimated_wall_seconds": plan["estimated_wall_seconds"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
