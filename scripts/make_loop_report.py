#!/usr/bin/env python3
"""Render the real-data Lab Loop report, figures, model card, demo, and README block from JSON."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = Path("reports/loop")
README_BEGIN = "<!-- LOOP:BEGIN -->"
README_END = "<!-- LOOP:END -->"
STRATEGIES = (
    "adaptive_full", "adaptive_greedy", "adaptive_ucb", "max_variance",
    "random", "zeroshot_naive_sign", "zeroshot_oracle_sign",
)
DISPLAY_NAMES = {
    "adaptive_full": "Adaptive full",
    "adaptive_greedy": "Adaptive greedy",
    "adaptive_ucb": "Adaptive UCB",
    "max_variance": "Max variance",
    "random": "Random",
    "zeroshot_naive_sign": "Zero-shot, project sign",
    "zeroshot_oracle_sign": "Zero-shot, oracle sign",
}
TARGET_NAMES = {"function": "Function", "stability": "Stability"}


class LoopReportError(ValueError):
    """Report inputs are incomplete, malformed, or not verified real results."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LoopReportError(f"{path}: cannot read report JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise LoopReportError(f"{path}: expected a JSON object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise LoopReportError(f"{path}: cannot hash report input: {exc}") from exc
    return digest.hexdigest()


def _real_provenance(payload: dict[str, Any], path: Path) -> None:
    if payload.get("data_origin") != "REAL":
        raise LoopReportError(f"{path}: user-facing report inputs must declare data_origin REAL")
    if not isinstance(payload.get("dataset_ids"), list) or not payload["dataset_ids"]:
        raise LoopReportError(f"{path}: missing real dataset_ids")
    if not isinstance(payload.get("dataset_checksums"), dict) or not payload["dataset_checksums"]:
        raise LoopReportError(f"{path}: missing real dataset_checksums")


def load_inputs(root: Path = ROOT) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Path]]:
    aggregate_path = root / REPORT_DIR / "aggregated.json"
    frozen_path = root / REPORT_DIR / "frozen_loop_params.json"
    episode_dir = root / REPORT_DIR / "episodes"
    aggregate = _read_json(aggregate_path)
    frozen = _read_json(frozen_path)
    _real_provenance(aggregate, aggregate_path)
    _real_provenance(frozen, frozen_path)
    if aggregate.get("split") != "test" or frozen.get("split") != "dev":
        raise LoopReportError("aggregate must describe the registered test split and frozen parameters must come from dev")
    if not aggregate.get("prereg_commit") or frozen.get("prereg_commit") != aggregate.get("prereg_commit"):
        raise LoopReportError("aggregate and dev-frozen parameters must cite the same preregistration commit")
    for field in ("config_hash", "n_seeds"):
        if aggregate.get(field) != frozen.get(field):
            raise LoopReportError(f"aggregate and frozen parameters disagree on configuration field {field!r}")
    if set(aggregate["dataset_ids"]) & set(frozen["dataset_ids"]):
        raise LoopReportError("dev-tuning and held-out test dataset IDs overlap")
    if aggregate.get("frozen_loop_params_sha256") is None:
        raise LoopReportError(f"{aggregate_path}: missing frozen_loop_params_sha256")
    if aggregate.get("frozen_loop_params_sha256") != _sha256(frozen_path):
        raise LoopReportError(f"{aggregate_path}: frozen parameter hash does not match {frozen_path}")
    if not isinstance(aggregate.get("aggregate_by_target"), dict):
        raise LoopReportError(f"{aggregate_path}: missing aggregate_by_target")
    if not isinstance(aggregate.get("assays"), list) or not aggregate["assays"]:
        raise LoopReportError(f"{aggregate_path}: missing assay inventory summaries")
    if not episode_dir.is_dir():
        raise LoopReportError(f"{episode_dir}: held-out episode JSON directory is missing")

    episode_paths = sorted(episode_dir.glob("*.json"))
    if not episode_paths:
        raise LoopReportError(f"{episode_dir}: no per-seed JSON episodes found")
    episodes: list[dict[str, Any]] = []
    path_by_episode: dict[str, Path] = {}
    for path in episode_paths:
        payload = _read_json(path)
        _real_provenance(payload, path)
        for field in ("config_hash", "prereg_commit", "frozen_loop_params_sha256"):
            expected = aggregate.get(field)
            if payload.get(field) != expected:
                raise LoopReportError(f"{path}: provenance field {field!r} does not match the aggregate")
        if payload.get("split") != "test":
            continue
        if payload.get("target") not in TARGET_NAMES or payload.get("condition") not in {"as_is", "sign_flipped"}:
            raise LoopReportError(f"{path}: invalid target or condition in held-out episode")
        for field in ("assay_id", "strategy", "seed", "metrics", "rounds"):
            if field not in payload:
                raise LoopReportError(f"{path}: missing required episode field {field!r}")
        assay_id = str(payload["assay_id"])
        if payload.get("dataset_ids") != [assay_id] or assay_id not in aggregate["dataset_ids"]:
            raise LoopReportError(f"{path}: episode dataset_ids do not identify its held-out assay")
        expected_checksums = {
            key.split(f"{assay_id}:", 1)[1]: checksum
            for key, checksum in aggregate["dataset_checksums"].items()
            if key.startswith(f"{assay_id}:")
        }
        if payload.get("dataset_checksums") != expected_checksums:
            raise LoopReportError(f"{path}: assay dataset_checksums do not match the aggregate")
        episodes.append(payload)
        path_by_episode[f"{payload['assay_id']}|{payload['condition']}|{payload['strategy']}|{payload['seed']}"] = path
    if not episodes:
        raise LoopReportError(f"{episode_dir}: no test-split episode JSON found")
    expected_count = aggregate.get("episode_count")
    if type(expected_count) is not int or len(episodes) != expected_count:
        raise LoopReportError(
            f"{episode_dir}: found {len(episodes)} test episodes; aggregate records {expected_count!r}"
        )
    if {episode["assay_id"] for episode in episodes} != {assay["assay_id"] for assay in aggregate["assays"]}:
        raise LoopReportError("held-out episodes and aggregate assay inventory disagree")
    return aggregate, frozen, episodes, path_by_episode


def _number(value: Any, digits: int = 3) -> str:
    number = float(value)
    if not math.isfinite(number):
        raise LoopReportError(f"cannot render non-finite report value {value!r}")
    return f"{number:.{digits}f}"


def _integer(value: Any) -> str:
    if type(value) is not int:
        raise LoopReportError(f"expected JSON integer, got {value!r}")
    return str(value)


def _lookup_primary(aggregate: dict[str, Any], target: str, assay_id: str, condition: str, strategy: str) -> dict[str, Any]:
    rows = aggregate["aggregate_by_target"][target]["by_assay_condition_strategy"]
    matches = [row for row in rows if row["assay_id"] == assay_id and row["condition"] == condition and row["strategy"] == strategy]
    if len(matches) != 1:
        raise LoopReportError(
            f"aggregate_by_target.{target}: expected one row for {assay_id}/{condition}/{strategy}, found {len(matches)}"
        )
    return matches[0]


def _comparison(aggregate: dict[str, Any], target: str, condition: str, baseline: str) -> dict[str, int]:
    key = f"{condition}:adaptive_full_vs_{baseline}"
    try:
        return aggregate["aggregate_by_target"][target]["across_assay_comparisons"][key]
    except KeyError as exc:
        raise LoopReportError(f"aggregate_by_target.{target}: missing comparison {key}") from exc


def _wins_line(summary: dict[str, int]) -> str:
    return f"{_integer(summary['wins'])}/{_integer(summary['ties'])}/{_integer(summary['losses'])}"


def _assay_summary(aggregate: dict[str, Any], assay_id: str) -> dict[str, Any]:
    rows = [row for row in aggregate["assays"] if row["assay_id"] == assay_id]
    if len(rows) != 1:
        raise LoopReportError(f"aggregate assay metadata: expected one row for {assay_id}, found {len(rows)}")
    return rows[0]


def _target_assays(aggregate: dict[str, Any], target: str) -> list[dict[str, Any]]:
    return sorted((row for row in aggregate["assays"] if row["target"] == target), key=lambda row: row["assay_id"])


def _mean(values: Iterable[float]) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(finite)) if finite else None


def _secondary_rows(episodes: list[dict[str, Any]], target: str) -> list[dict[str, Any]]:
    strategies = sorted({str(episode["strategy"]) for episode in episodes if episode["target"] == target and episode["condition"] == "as_is"})
    output = []
    for strategy in strategies:
        selected = [episode for episode in episodes if episode["target"] == target and episode["condition"] == "as_is" and episode["strategy"] == strategy]
        final_spearman = []
        direction_correct = []
        for episode in selected:
            rounds = episode["rounds"]
            if rounds:
                value = rounds[-1].get("adapter_oracle_spearman_unqueried")
                if value is not None:
                    final_spearman.append(float(value))
                value = episode["metrics"].get("direction_correct_final")
                if value is not None:
                    direction_correct.append(float(bool(value)))
        output.append({
            "strategy": strategy,
            "discovery_curve_auc": _mean(episode["metrics"].get("discovery_curve_auc") for episode in selected),
            "best_found_percentile": _mean(episode["metrics"].get("best_found_percentile") for episode in selected),
            "final_spearman": _mean(final_spearman),
            "direction_correct_rate": _mean(direction_correct),
            "final_interval_coverage": _mean(episode["metrics"].get("interval_coverage_final") for episode in selected),
        })
    return output


def _render_primary_tables(aggregate: dict[str, Any]) -> str:
    lines: list[str] = []
    for target in ("function", "stability"):
        assays = _target_assays(aggregate, target)
        lines.extend((f"### {TARGET_NAMES[target]}", "", "| Assay | Strategy | EF@B mean (bootstrap CI over seeds) |", "|---|---|---:|"))
        for assay in assays:
            for strategy in STRATEGIES:
                row = _lookup_primary(aggregate, target, assay["assay_id"], "as_is", strategy)
                metric = f"{_number(row['EF@B_mean'])} [{_number(row['EF@B_ci_low'])}, {_number(row['EF@B_ci_high'])}]"
                lines.append(f"| `{assay['assay_id']}` | {DISPLAY_NAMES[strategy]} | {metric} |")
        lines.append("")
    return "\n".join(lines).rstrip()


def _render_assay_inventory(aggregate: dict[str, Any]) -> str:
    lines = [
        "| Target | Assay | Scored | Labeled | Scored ∩ labeled | Scored-pool coverage | Label min / median / max |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for assay in sorted(aggregate["assays"], key=lambda row: (row["target"], row["assay_id"])):
        distribution = assay["label_distribution"]
        lines.append(
            f"| {TARGET_NAMES[assay['target']]} | `{assay['assay_id']}` | {_integer(assay['n_scored'])} | "
            f"{_integer(assay['n_labels'])} | {_integer(assay['n_intersection'])} | "
            f"{_number(assay['coverage_fraction_of_scored_pool'] * 100)}% | "
            f"{_number(distribution['min'])} / {_number(distribution['median'])} / {_number(distribution['max'])} |"
        )
    return "\n".join(lines)


def _render_comparisons(aggregate: dict[str, Any]) -> str:
    lines = ["| Target | Condition | Adaptive full vs random (W/T/L) | Adaptive full vs oracle-sign zero-shot (W/T/L) | Inference status |", "|---|---|---:|---:|---|"]
    for target in ("function", "stability"):
        status = aggregate.get("cross_assay_inference", {}).get(target, "descriptive only")
        for condition in ("as_is", "sign_flipped"):
            lines.append(
                f"| {TARGET_NAMES[target]} | `{condition}` | {_wins_line(_comparison(aggregate, target, condition, 'random'))} | "
                f"{_wins_line(_comparison(aggregate, target, condition, 'zeroshot_oracle_sign'))} | {status} |"
            )
    return "\n".join(lines)


def _render_sign_flip(aggregate: dict[str, Any]) -> str:
    lines = ["| Target | Assay | Adaptive full EF@B, as-is | Adaptive full EF@B, sign-flipped |", "|---|---|---:|---:|"]
    for target in ("function", "stability"):
        for assay in _target_assays(aggregate, target):
            as_is = _lookup_primary(aggregate, target, assay["assay_id"], "as_is", "adaptive_full")
            flipped = _lookup_primary(aggregate, target, assay["assay_id"], "sign_flipped", "adaptive_full")
            lines.append(
                f"| {TARGET_NAMES[target]} | `{assay['assay_id']}` | {_number(as_is['EF@B_mean'])} | "
                f"{_number(flipped['EF@B_mean'])} |"
            )
    return "\n".join(lines)


def _render_secondary(episodes: list[dict[str, Any]]) -> str:
    lines = ["| Target | Strategy | Discovery-curve AUC | Best-found percentile | Final unqueried Spearman | Direction correct rate | Empirical interval coverage |", "|---|---|---:|---:|---:|---:|---:|"]
    for target in ("function", "stability"):
        for row in _secondary_rows(episodes, target):
            cells = [
                "—" if row[name] is None else _number(row[name] * 100 if name in {"direction_correct_rate", "final_interval_coverage"} else row[name])
                for name in ("discovery_curve_auc", "best_found_percentile", "final_spearman", "direction_correct_rate", "final_interval_coverage")
            ]
            lines.append(f"| {TARGET_NAMES[target]} | {DISPLAY_NAMES[row['strategy']]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_loop_report(aggregate: dict[str, Any], frozen: dict[str, Any], episodes: list[dict[str, Any]]) -> str:
    _real_provenance(aggregate, Path("reports/loop/aggregated.json"))
    _real_provenance(frozen, Path("reports/loop/frozen_loop_params.json"))
    primary = _render_primary_tables(aggregate)
    assay_inventory = _render_assay_inventory(aggregate)
    comparisons = _render_comparisons(aggregate)
    sign_flip = _render_sign_flip(aggregate)
    secondary = _render_secondary(episodes)
    provenance_lines = [f"| `{key}` | `{value}` |" for key, value in sorted(aggregate["dataset_checksums"].items())]
    provenance_table = "| Dataset ID | SHA-256 |\n|---|---|\n" + "\n".join(provenance_lines)
    calibration_lines = ["| Target | Dev variance inflation | Dev coverage before | Dev coverage after | Held-out adaptive coverage |", "|---|---:|---:|---:|---:|"]
    for target in ("function", "stability"):
        selection = frozen.get("selection", {}).get(target)
        if not isinstance(selection, dict):
            raise LoopReportError(f"frozen parameters: missing selection for target {target}")
        test_coverage = _mean(
            episode["metrics"].get("interval_coverage_final")
            for episode in episodes
            if episode["target"] == target and episode["condition"] == "as_is" and episode["strategy"] == "adaptive_full"
        )
        if test_coverage is None:
            raise LoopReportError(f"no held-out adaptive interval coverage found for {target}")
        calibration_lines.append(
            f"| {TARGET_NAMES[target]} | {_number(selection['variance_inflation'])} | "
            f"{_number(selection['dev_interval_coverage_before_inflation'] * 100)}% | "
            f"{_number(selection['dev_interval_coverage_after_inflation'] * 100)}% | {_number(test_coverage * 100)}% |"
        )
    lines = [
        "# Xynapse Lab Loop — held-out real-data report",
        "",
        "## Summary",
        "",
        "This report is generated from the committed real-data JSON artifacts. The primary metric is EF@B; the complete per-assay, per-strategy results and bootstrap intervals are below. Cross-assay comparisons are descriptive only at the available assay counts. The deliberately favorable zero-shot oracle-sign baseline uses the full assay orientation and is not available at deployment time; the comparison table reports the observed results without a superiority claim.",
        "",
        "The DMS measurements are treated as a sealed simulated-lab oracle. This is an evaluation over measured database labels, not a wet-lab result. Predictions are computational hypotheses, not experimental findings.",
        "",
        "## Registered evaluation and provenance",
        "",
        f"- Data origin: `{aggregate['data_origin']}`.",
        f"- Split: `{aggregate['split']}`; preregistration commit: `{aggregate['prereg_commit']}`.",
        f"- Episode count: {_integer(aggregate['episode_count'])}; seeds per assay/strategy/condition: {_integer(aggregate['n_seeds'])}.",
        f"- Frozen loop parameter SHA-256: `{aggregate['frozen_loop_params_sha256']}`.",
        f"- Held-out test dataset IDs: {', '.join(f'`{value}`' for value in sorted(aggregate['dataset_ids']))}.",
        f"- Dev-tuning dataset IDs: {', '.join(f'`{value}`' for value in sorted(frozen['dataset_ids']))}.",
        "",
        "Exact checksums recorded by the held-out aggregate artifact:",
        "",
        provenance_table,
        "",
        "Dev-tuning and calibration input checksums are recorded separately in `reports/loop/frozen_loop_params.json`; they are not the held-out test data listed above.",
        "",
        "## Assay label and pool coverage",
        "",
        assay_inventory,
        "",
        "Pool size is the intersection of scored and labeled substitutions; coverage is that intersection divided by the scored pool size. Label distributions are shown to make assay scale and range differences visible.",
        "",
        "## Primary metric: EF@B",
        "",
        "Per-assay means and seed-bootstrap intervals are reported for the as-is condition. The oracle-sign baseline is intentionally favorable because its orientation is computed with the full assay labels; it is a diagnostic upper-bound comparator, not an online strategy.",
        "",
        primary,
        "",
        "### Across-assay comparisons",
        "",
        "Win/tie/loss counts compare per-assay mean EF@B. They are descriptive only; the registered minimum for Wilcoxon inference is not met for either target.",
        "",
        comparisons,
        "",
        "### Sign-flipped condition",
        "",
        "Adaptive full retains the same acquisition behavior when assay values and objective are sign-flipped. This is a mechanism check, not an additional independent real-data sample.",
        "",
        sign_flip,
        "",
        "## Exploratory secondary metrics",
        "",
        "These metrics are secondary and do not support the headline comparison. Values are means over the held-out per-seed episodes in the as-is condition. Direction correctness is computed only where the direction state is resolved.",
        "",
        secondary,
        "",
        "## Calibration",
        "",
        "The variance-inflation scalar was selected on dev episodes only. Held-out coverage is reported empirically; acquisition-biased labels invalidate split-conformal coverage guarantees, so these values are not a coverage guarantee.",
        "",
        "| Target | Dev variance inflation | Dev coverage before | Dev coverage after | Held-out adaptive coverage |",
        "|---|---:|---:|---:|---:|",
        *calibration_lines[2:],
        "",
        "## Figures",
        "",
        "The plotted trajectories use per-seed JSON episode records, with assay-equal weighting and bootstrap intervals across seeds.",
        "",
        *[f"![{title}](figures/{filename})" for title, filename in _figure_names()],
        "",
        "## Limitations and interpretation",
        "",
        "- The frozen zero-shot signal is modest; any improvement from a small assay primarily reflects adaptation to that assay's labels.",
        "- DMS-oracle evaluations use measured database labels as simulated queries and are not wet-lab experiments.",
        "- The frozen ESM-2 model inherits the repository's pre-training exposure caveat.",
        "- Calibration is empirical under acquisition bias; no split-conformal guarantee is claimed.",
        "- All existing repository limitations remain applicable. No clinical validity is claimed.",
        "",
        "Predictions are computational hypotheses, not experimental findings.",
    ]
    return "\n".join(lines) + "\n"


def render_readme_block(aggregate: dict[str, Any]) -> str:
    _real_provenance(aggregate, Path("reports/loop/aggregated.json"))
    comparisons = []
    for target in ("function", "stability"):
        random = _comparison(aggregate, target, "as_is", "random")
        oracle = _comparison(aggregate, target, "as_is", "zeroshot_oracle_sign")
        comparisons.append(
            f"| {TARGET_NAMES[target]} | {_wins_line(random)} | {_wins_line(oracle)} | "
            f"{aggregate.get('cross_assay_inference', {}).get(target, 'descriptive only')} |"
        )
    assays = sorted({row["assay_id"] for row in aggregate["assays"]})
    return "\n".join([
        "## Lab Loop: real-data results",
        "",
        "The Lab Loop proposes assay-specific variants using a Bayesian adapter over frozen Tier-1 outputs. Results below come from the registered held-out DMS evaluation; DMS labels act as a simulated query oracle, not a wet-lab experiment.",
        "",
        "| Target | Adaptive full vs random (W/T/L) | Adaptive full vs favorable oracle-sign zero-shot (W/T/L) | Cross-assay status |",
        "|---|---:|---:|---|",
        *comparisons,
        "",
        f"Held-out assays: {', '.join(f'`{assay}`' for assay in assays)}. These comparisons are descriptive only at the available assay counts; no superiority headline claim is made.",
        "",
        "See [`reports/loop/LOOP_REPORT.md`](reports/loop/LOOP_REPORT.md) for per-assay EF@B, uncertainty intervals, sign-flip analysis, empirical calibration and limitations. Exact data IDs and checksums are recorded in `reports/loop/aggregated.json` and [`docs/loop/DATA_INVENTORY.md`](docs/loop/DATA_INVENTORY.md).",
        "",
        "Predictions are computational hypotheses, not experimental findings.",
    ])


def _readme_with_block(original: str, block: str) -> str:
    begin_count, end_count = original.count(README_BEGIN), original.count(README_END)
    if begin_count == 0 and end_count == 0:
        prefix = original if original.endswith("\n") else original + "\n"
        return f"{prefix}{README_BEGIN}\n\n{block}\n\n{README_END}\n"
    if begin_count != 1 or end_count != 1 or original.index(README_BEGIN) > original.index(README_END):
        raise LoopReportError("README.md must contain exactly one ordered LOOP marker pair")
    prefix, remainder = original.split(README_BEGIN, 1)
    _, suffix = remainder.split(README_END, 1)
    return f"{prefix}{README_BEGIN}\n\n{block}\n\n{README_END}{suffix}"


def render_model_card(aggregate: dict[str, Any], frozen: dict[str, Any]) -> str:
    lines = [
        "# Xynapse Lab Loop adapter model card",
        "",
        "## Intended use",
        "",
        "The adapter ranks scored single-amino-acid substitutions for follow-up in a user-defined assay. It uses frozen Tier-1 candidate features and outputs plus the user's measured assay values. It is intended for research prioritization and hypothesis generation, not clinical decisions or as a substitute for experimental measurement.",
        "",
        "## Model and inputs",
        "",
        "A grouped Bayesian linear adapter gives frozen-model anchor features weaker shrinkage than residual Tier-1 features, fits uncertainty from the assay observations, and infers anchor-to-assay direction from observed labels. The acquisition policy balances predicted objective value, epistemic uncertainty, and position-level diversity. Frozen base models are not refit or recalibrated by this feature.",
        "",
        f"Evaluation data origin: `{aggregate['data_origin']}`. The registered held-out evaluation uses {', '.join(f'`{value}`' for value in sorted(aggregate['dataset_ids']))}. Dev-tuning inputs are separately recorded in `reports/loop/frozen_loop_params.json`.",
        "",
        "## Evaluation summary",
        "",
        "The primary metric is EF@B. Per-assay results, bootstrap intervals, target-level win/tie/loss counts, sign-flip checks, and empirical interval coverage are generated from `reports/loop/aggregated.json` and the per-seed episode JSON. Cross-assay results are descriptive only at the available assay counts. The adaptive policy's advantage over random does not imply an advantage over the deliberately favorable oracle-sign baseline.",
        "",
        "The frozen parameter selection and variance-inflation calibration use dev data; the held-out split is evaluated once. Dataset IDs, checksums, split, and preregistration metadata are recorded in the aggregate JSON and `docs/loop/DATA_INVENTORY.md`.",
        "",
        "## Limitations and ethical considerations",
        "",
        "- Measured DMS labels used by the simulator represent a database-label oracle, not a wet-lab result.",
        "- Acquisition-biased observations invalidate split-conformal coverage guarantees. Reported held-out coverage is empirical only.",
        "- The frozen zero-shot signal is modest; adaptation can overfit small or unrepresentative assays.",
        "- The frozen ESM-2 model inherits the repository's pre-training exposure caveat.",
        "- Dataset coverage is limited to the recorded assays and scored/labeled intersections. Do not generalize beyond them without independent evaluation.",
        "- Predictions are computational hypotheses, not experimental findings or clinical diagnoses.",
        "",
        "## Reproducibility",
        "",
        f"Frozen parameter SHA-256: `{aggregate['frozen_loop_params_sha256']}`. The selected parameters are recorded in `reports/loop/frozen_loop_params.json`; full provenance is in `reports/loop/aggregated.json`.",
        "",
        "Predictions are computational hypotheses, not experimental findings.",
    ]
    return "\n".join(lines) + "\n"


def render_demo_script(aggregate: dict[str, Any]) -> str:
    function_random = _comparison(aggregate, "function", "as_is", "random")
    function_oracle = _comparison(aggregate, "function", "as_is", "zeroshot_oracle_sign")
    stability_random = _comparison(aggregate, "stability", "as_is", "random")
    stability_oracle = _comparison(aggregate, "stability", "as_is", "zeroshot_oracle_sign")
    lines = [
        "# Lab Loop live demo script",
        "",
        "## Walk-through",
        "",
        "Start in the main Xynapse AI dashboard and choose Lab Loop from the Workspace control. With the verified real PTEN pool and its recorded DMS assay selected, point out the REAL provenance badge and checksummed dataset inventory before creating a session.",
        "",
        "Create a real-pool session, choose the objective that matches the assay, and propose the next batch. Explain the cold-start diversity selection, the reason labels, and how the exported CSV can go to an experimental team.",
        "",
        "Upload a measured-result CSV. Show the row-level validation report, including wild-type checks and duplicate handling, then ingest valid measurements. Point to the inferred direction state and uncertainty diagnostics; do not describe an ambiguous state as resolved.",
        "",
        "Open the live DMS-oracle demonstration only to explain the evaluation mechanism. The database labels are revealed to the selector only after a variant is proposed. Emphasize that this is a simulated query loop over measured DMS labels, not a wet-lab result.",
        "",
        f"Show the held-out comparison and say the exact truth: for function, adaptive full versus random is {_wins_line(function_random)}, while versus the favorable oracle-sign baseline it is {_wins_line(function_oracle)}; for stability, those comparisons are {_wins_line(stability_random)} and {_wins_line(stability_oracle)}. The aggregate marks cross-assay inference descriptive only. Do not claim uniform superiority.",
        "",
        "Finish on empirical coverage and the limitations panel: calibration is fit on dev data, acquisition bias invalidates split-conformal guarantees, and all predictions are computational hypotheses.",
        "",
        "## Tough judge questions",
        "",
        "**Did the adapter beat the strongest baseline?** Not consistently. The oracle-sign zero-shot baseline is intentionally advantaged because it knows the full assay orientation; the target-specific held-out win/tie/loss records are in `reports/loop/aggregated.json` under `aggregate_by_target.*.across_assay_comparisons`.",
        "",
        "**Is the demo a wet-lab result?** No. It replays measured DMS database labels as a sealed simulated oracle. No experiment was performed for this evaluation.",
        "",
        "**Why report uncertainty if coverage is imperfect?** The adapter reports posterior uncertainty and empirically measured interval coverage. The intervals are not split-conformal guarantees under acquisition-biased selection.",
        "",
        "**What is frozen?** The Tier-1 predictors and their recorded thresholds remain unchanged. The Lab Loop only fits a per-assay Bayesian adapter over their verified outputs and user measurements.",
        "",
        "**Where are the claims sourced?** Primary metrics and provenance are in `reports/loop/aggregated.json`; per-seed trajectories are in `reports/loop/episodes/`; frozen calibration and parameter selection are in `reports/loop/frozen_loop_params.json`.",
        "",
        "Predictions are computational hypotheses, not experimental findings.",
    ]
    return "\n".join(lines) + "\n"


def _figure_names() -> list[tuple[str, str]]:
    names = []
    for target in ("function", "stability"):
        for condition in ("as_is", "sign_flipped"):
            names.append((f"{TARGET_NAMES[target]} discovery curve, {condition.replace('_', ' ')}", f"loop_discovery_{target}_{condition}_real.png"))
        names.extend([
            (f"{TARGET_NAMES[target]} adapter rank correlation", f"loop_spearman_{target}_real.png"),
            (f"{TARGET_NAMES[target]} direction inference", f"loop_direction_{target}_real.png"),
            (f"{TARGET_NAMES[target]} empirical interval coverage", f"loop_coverage_{target}_real.png"),
        ])
    return names


def _metric_at_round(episode: dict[str, Any], metric: str, index: int) -> float | None:
    if index >= len(episode["rounds"]):
        return None
    round_record = episode["rounds"][index]
    value = round_record.get(metric)
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value) if metric == "direction_correct" else None
    number = float(value)
    return number if math.isfinite(number) else None


def _bootstrap_seed(seed_base: int, target: str, condition: str, strategy: str, metric: str, round_index: int) -> int:
    material = "|".join((str(seed_base), target, condition, strategy, metric, str(round_index)))
    return int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest()[:8], "big")


def _curve_point(
    episodes: list[dict[str, Any]],
    target: str,
    condition: str,
    strategy: str,
    metric: str,
    round_index: int,
    bootstrap_B: int,
    seed_base: int,
) -> tuple[float, float, float] | None:
    selected = [episode for episode in episodes if episode["target"] == target and episode["condition"] == condition and episode["strategy"] == strategy]
    per_assay: dict[str, list[float]] = {}
    for episode in selected:
        value = _metric_at_round(episode, metric, round_index)
        if value is not None:
            per_assay.setdefault(str(episode["assay_id"]), []).append(value)
    assay_values = [np.asarray(values, dtype=float) for _, values in sorted(per_assay.items()) if values]
    if not assay_values:
        return None
    if type(bootstrap_B) is not int or bootstrap_B < 1:
        raise LoopReportError(f"bootstrap_B must be a positive integer, got {bootstrap_B!r}")
    mean = float(np.mean([values.mean() for values in assay_values]))
    rng = np.random.default_rng(_bootstrap_seed(seed_base, target, condition, strategy, metric, round_index))
    bootstrap_means = np.zeros(bootstrap_B, dtype=float)
    for values in assay_values:
        sample_indices = rng.integers(0, len(values), size=(bootstrap_B, len(values)))
        bootstrap_means += values[sample_indices].mean(axis=1)
    bootstrap_means /= len(assay_values)
    lower, upper = np.quantile(bootstrap_means, (0.025, 0.975))
    return mean, float(lower), float(upper)


def _figure_bootstrap_settings(root: Path, aggregate: dict[str, Any]) -> tuple[int, int]:
    config_path = root / "configs/loop.yaml"
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise LoopReportError(f"{config_path}: cannot read figure bootstrap settings: {exc}") from exc
    bootstrap_B = config.get("bootstrap_B") if isinstance(config, dict) else None
    seed_base = config.get("seed_base") if isinstance(config, dict) else None
    if type(bootstrap_B) is not int or bootstrap_B < 1:
        raise LoopReportError(f"{config_path}: bootstrap_B must be a positive integer")
    if type(seed_base) is not int or seed_base != aggregate.get("seed_base"):
        raise LoopReportError(f"{config_path}: seed_base does not match the real aggregate")
    return bootstrap_B, seed_base


def _render_curve_figure(
    path: Path,
    episodes: list[dict[str, Any]],
    target: str,
    condition: str,
    metric: str,
    title: str,
    ylabel: str,
    bootstrap_B: int,
    seed_base: int,
) -> None:
    fig, axis = plt.subplots(figsize=(9.2, 5.4), constrained_layout=True)
    applicable = [episode for episode in episodes if episode["target"] == target and episode["condition"] == condition]
    max_rounds = max((len(episode["rounds"]) for episode in applicable), default=0)
    strategies = STRATEGIES if metric == "hits_in_top_q" else ("adaptive_full", "adaptive_greedy", "adaptive_ucb")
    for strategy in strategies:
        round_points = [
            (index, _curve_point(episodes, target, condition, strategy, metric, index, bootstrap_B, seed_base))
            for index in range(max_rounds)
        ]
        round_points = [(index, point) for index, point in round_points if point is not None]
        if not round_points:
            continue
        queries = []
        for index, _point in round_points:
            batch_sizes = [episode["rounds"][index].get("cumulative_queries") for episode in applicable if len(episode["rounds"]) > index]
            if batch_sizes:
                queries.append(float(np.mean(batch_sizes)))
        points = [point for _, point in round_points]
        queries = queries[:len(points)]
        means = np.asarray([point[0] for point in points], dtype=float)
        lower = np.asarray([point[1] for point in points], dtype=float)
        upper = np.asarray([point[2] for point in points], dtype=float)
        axis.plot(queries, means, marker="o", linewidth=1.7, label=DISPLAY_NAMES[strategy])
        axis.fill_between(queries, lower, upper, alpha=0.14)
    axis.set_title(title)
    axis.set_xlabel("Cumulative experiments")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.25)
    axis.legend(loc="best", fontsize="small")
    fig.savefig(path, dpi=150, metadata={"Software": "Xynapse Lab Loop report renderer"})
    plt.close(fig)


def _render_diagnostic_figure(
    path: Path,
    episodes: list[dict[str, Any]],
    target: str,
    metric: str,
    title: str,
    ylabel: str,
    bootstrap_B: int,
    seed_base: int,
) -> None:
    fig, axis = plt.subplots(figsize=(9.2, 5.4), constrained_layout=True)
    applicable = [episode for episode in episodes if episode["target"] == target and episode["condition"] == "as_is"]
    max_rounds = max((len(episode["rounds"]) for episode in applicable), default=0)
    strategies = ("adaptive_full", "adaptive_greedy", "adaptive_ucb")
    for strategy in strategies:
        means: list[float] = []
        lower: list[float] = []
        upper: list[float] = []
        queries: list[float] = []
        for round_index in range(max_rounds):
            point = _curve_point(episodes, target, "as_is", strategy, metric, round_index, bootstrap_B, seed_base)
            if point is None:
                continue
            means.append(point[0])
            lower.append(point[1])
            upper.append(point[2])
            batch_sizes = [episode["rounds"][round_index].get("cumulative_queries") for episode in applicable if episode["strategy"] == strategy and len(episode["rounds"]) > round_index]
            if batch_sizes:
                queries.append(float(np.mean(batch_sizes)))
        if means and len(queries) == len(means):
            axis.plot(queries, means, marker="o", linewidth=1.7, label=DISPLAY_NAMES[strategy])
            axis.fill_between(queries, lower, upper, alpha=0.14)
    axis.set_title(title)
    axis.set_xlabel("Cumulative experiments")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.25)
    axis.legend(loc="best", fontsize="small")
    fig.savefig(path, dpi=150, metadata={"Software": "Xynapse Lab Loop report renderer"})
    plt.close(fig)


def _figure_sources(aggregate: dict[str, Any], paths: list[Path], source_json: dict[str, str]) -> dict[str, Any]:
    return {
        "data_origin": "REAL",
        "dataset_ids": sorted(aggregate["dataset_ids"]),
        "dataset_checksums": dict(sorted(aggregate["dataset_checksums"].items())),
        "source_json": dict(sorted(source_json.items())),
        "figures": {
            path.name: {"sha256": _sha256(path), "source": "reports/loop/aggregated.json and reports/loop/episodes/*.json"}
            for path in sorted(paths)
        },
    }


def make_figures(root: Path, aggregate: dict[str, Any], episodes: list[dict[str, Any]], paths_by_episode: dict[str, Path]) -> dict[str, Any]:
    figure_dir = root / REPORT_DIR / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    output_paths: list[Path] = []
    bootstrap_B, seed_base = _figure_bootstrap_settings(root, aggregate)
    for target in ("function", "stability"):
        for condition in ("as_is", "sign_flipped"):
            path = figure_dir / f"loop_discovery_{target}_{condition}_real.png"
            _render_curve_figure(path, episodes, target, condition, "hits_in_top_q", f"{TARGET_NAMES[target]} discovery — {condition.replace('_', ' ')}", "Hits in top-q set", bootstrap_B, seed_base)
            output_paths.append(path)
        for metric, title, ylabel, prefix in (
            ("adapter_oracle_spearman_unqueried", f"{TARGET_NAMES[target]} adapter rank correlation", "Spearman correlation", "spearman"),
            ("direction_correct", f"{TARGET_NAMES[target]} direction inference", "Resolved direction correct fraction", "direction"),
            ("interval_coverage_unqueried", f"{TARGET_NAMES[target]} empirical interval coverage", "Empirical coverage fraction", "coverage"),
        ):
            path = figure_dir / f"loop_{prefix}_{target}_real.png"
            _render_diagnostic_figure(path, episodes, target, metric, title, ylabel, bootstrap_B, seed_base)
            output_paths.append(path)
    aggregate_path = root / REPORT_DIR / "aggregated.json"
    source_json = {"reports/loop/aggregated.json": _sha256(aggregate_path)}
    source_json.update({f"reports/loop/episodes/{path.name}": _sha256(path) for path in paths_by_episode.values()})
    manifest = _figure_sources(aggregate, output_paths, source_json)
    manifest_path = root / REPORT_DIR / "figure_sources.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def render_documents(root: Path = ROOT) -> dict[str, str]:
    aggregate, frozen, episodes, _ = load_inputs(root)
    readme_path = root / "README.md"
    try:
        readme_original = readme_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise LoopReportError(f"{readme_path}: cannot read README: {exc}") from exc
    block = render_readme_block(aggregate)
    return {
        "reports/loop/LOOP_REPORT.md": render_loop_report(aggregate, frozen, episodes),
        "README.md": _readme_with_block(readme_original, block),
        "README_BLOCK": block,
        "docs/model_cards/loop_adapter.md": render_model_card(aggregate, frozen),
        "docs/loop/DEMO_SCRIPT.md": render_demo_script(aggregate),
    }


def write_reports(root: Path = ROOT) -> dict[str, str]:
    aggregate, frozen, episodes, paths_by_episode = load_inputs(root)
    documents = render_documents(root)
    figure_sources = make_figures(root, aggregate, episodes, paths_by_episode)
    for relative, content in documents.items():
        if relative == "README_BLOCK":
            continue
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return {**documents, "figure_sources.json": json.dumps(figure_sources, sort_keys=True)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root holding the registered real JSON inputs")
    parser.add_argument("--check", action="store_true", help="verify rendered markdown is current without writing")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        rendered = render_documents(args.root)
        if args.check:
            for relative, expected in rendered.items():
                if relative == "README_BLOCK":
                    continue
                path = args.root / relative
                if not path.is_file() or path.read_text(encoding="utf-8") != expected:
                    raise LoopReportError(f"{path}: generated content is stale")
            print("LOOP report, README block, model card, and demo script are current")
        else:
            write_reports(args.root)
            print("Rendered real-data Lab Loop report, figures, model card, demo script, and README block")
    except (LoopReportError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
