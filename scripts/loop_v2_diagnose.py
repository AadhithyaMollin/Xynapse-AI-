#!/usr/bin/env python3
"""Diagnose v1's round-zero effect from saved episodes and verified real tables."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xynapse.loop.config import load_config
from xynapse.loop.v2.config import load_v2_config


class DiagnosisError(ValueError):
    """The saved v1 evidence or source data cannot support the H1 diagnosis."""


STRATEGIES = (
    "adaptive_full",
    "adaptive_greedy",
    "zeroshot_oracle_sign",
    "zeroshot_naive_sign",
)
ADAPTIVE_STRATEGIES = ("adaptive_full", "adaptive_greedy")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise DiagnosisError(f"{path}: cannot hash input: {exc}") from exc
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DiagnosisError(f"{path}: cannot read JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise DiagnosisError(f"{path}: expected a JSON object")
    return value


def _resolve_data_root(override: str | None, inventory: dict[str, Any]) -> tuple[Path, Path, str | None]:
    supplied = override or os.environ.get("XYNAPSE_DATA_ROOT")
    if supplied:
        candidate = Path(supplied).expanduser().resolve()
        if candidate.name == "processed" and candidate.is_dir():
            return candidate.parent, candidate, None
        processed = candidate / "processed"
        if candidate.is_dir() and processed.is_dir():
            return candidate, processed, None
        raise DiagnosisError(
            f"{candidate}: data root must contain processed/ or itself be the processed directory"
        )

    recorded = inventory.get("data_root")
    if isinstance(recorded, str) and recorded.strip():
        candidate = Path(recorded).expanduser()
        if candidate.is_dir() and (candidate / "processed").is_dir():
            return candidate.resolve(), (candidate / "processed").resolve(), None
    local_processed = ROOT / "processed"
    if local_processed.is_dir():
        reason = (
            "The root recorded in docs/loop/DATA_INVENTORY.json is unavailable; "
            "using the repository-local processed/ mirror after checksum verification."
        )
        return ROOT, local_processed.resolve(), reason
    raise DiagnosisError(
        "no usable data root: pass --data-root, set XYNAPSE_DATA_ROOT, or restore the verified processed/ mirror"
    )


def _verified_table(name: str, processed_dir: Path, inventory: dict[str, Any]) -> tuple[Path, str]:
    entries = inventory.get("processed_files")
    entry = entries.get(name) if isinstance(entries, dict) else None
    if not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str):
        raise DiagnosisError(f"DATA_INVENTORY.json has no checksum for processed_files.{name}")
    recorded_path = entry.get("path")
    if not isinstance(recorded_path, str) or Path(recorded_path).name != name:
        raise DiagnosisError(f"DATA_INVENTORY.json has an unexpected path for processed_files.{name}")
    path = processed_dir / name
    observed = _sha256(path)
    if observed != entry["sha256"]:
        raise DiagnosisError(
            f"{path}: SHA-256 mismatch; inventory={entry['sha256']}, observed={observed}"
        )
    return path, observed


def _key(row: Any) -> tuple[str, int, str, str]:
    try:
        position = int(row.position)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise DiagnosisError(f"invalid mutation position in source table row: {exc}") from exc
    if position < 1:
        raise DiagnosisError(f"mutation position must be 1-based, got {position}")
    return (str(row.protein_id), position, str(row.wt), str(row.mut))


def _load_frames(
    processed_dir: Path,
    inventory: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str]]:
    paths: dict[str, Path] = {}
    checksums: dict[str, str] = {}
    for name in ("features_tier1.parquet", "labels_ddg.parquet", "labels_function.parquet"):
        paths[name], checksums[name] = _verified_table(name, processed_dir, inventory)
    try:
        features = pd.read_parquet(paths["features_tier1.parquet"])
        labels_ddg = pd.read_parquet(paths["labels_ddg.parquet"])
        labels_function = pd.read_parquet(paths["labels_function.parquet"])
    except Exception as exc:
        raise DiagnosisError(f"verified Parquet input could not be read: {exc}") from exc

    key_columns = ("protein_id", "position", "wt", "mut")
    required_features = set(key_columns) | {"esm_llr"}
    if not required_features.issubset(features.columns):
        raise DiagnosisError(f"features_tier1.parquet is missing columns {sorted(required_features - set(features.columns))}")
    if not (set(key_columns) | {"ddg", "split_id", "cluster_id"}).issubset(labels_ddg.columns):
        raise DiagnosisError("labels_ddg.parquet does not satisfy the inspected stability label schema")
    if not (set(key_columns) | {"score_norm", "split_id", "cluster_id", "assay_id"}).issubset(labels_function.columns):
        raise DiagnosisError("labels_function.parquet does not satisfy the inspected function label schema")
    return features, labels_ddg, labels_function, checksums


def _assay_frames(
    assay: dict[str, Any],
    features: pd.DataFrame,
    labels_ddg: pd.DataFrame,
    labels_function: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[tuple[str, int, str, str], float]]:
    protein_id = str(assay["protein_id"])
    target = str(assay["target"])
    assay_id = str(assay["assay_id"])
    feature_rows = features.loc[features["protein_id"].astype("string").eq(protein_id)].copy()
    label_table = labels_function if target == "function" else labels_ddg
    mask = label_table["protein_id"].astype("string").eq(protein_id)
    mask &= label_table["split_id"].astype("string").eq("test")
    if target == "function":
        mask &= label_table["assay_id"].astype("string").eq(assay_id)
        value_column = "score_norm"
    else:
        value_column = "ddg"
    label_rows = label_table.loc[mask, ["protein_id", "position", "wt", "mut", value_column]].copy()

    feature_keys = [_key(row) for row in feature_rows.loc[:, ["protein_id", "position", "wt", "mut"]].itertuples(index=False)]
    label_keys = [_key(row) for row in label_rows.loc[:, ["protein_id", "position", "wt", "mut"]].itertuples(index=False)]
    if len(set(feature_keys)) != len(feature_keys):
        raise DiagnosisError(f"{assay_id}: feature table has duplicate mutation keys")
    if len(set(label_keys)) != len(label_keys):
        raise DiagnosisError(f"{assay_id}: oracle label table has duplicate mutation keys")
    label_values: dict[tuple[str, int, str, str], float] = {}
    for row, key in zip(label_rows.itertuples(index=False), label_keys):
        try:
            value = float(getattr(row, value_column))
        except (TypeError, ValueError, OverflowError) as exc:
            raise DiagnosisError(f"{assay_id}: non-numeric oracle value for {key}: {exc}") from exc
        if not math.isfinite(value):
            raise DiagnosisError(f"{assay_id}: non-finite oracle value for {key}")
        label_values[key] = value
    intersection = set(feature_keys) & set(label_values)
    if not intersection:
        raise DiagnosisError(f"{assay_id}: scored/labelled intersection is empty")
    return feature_rows, {key: label_values[key] for key in sorted(intersection)}


def _episode_candidates(episode_dir: Path, assay_ids: set[str]) -> list[tuple[Path, dict[str, Any]]]:
    matches: list[tuple[Path, dict[str, Any]]] = []
    for path in sorted(episode_dir.glob("*.json")):
        payload = _read_json(path)
        if (
            payload.get("assay_id") in assay_ids
            and payload.get("condition") == "as_is"
            and payload.get("strategy") in STRATEGIES
            and payload.get("split") == "test"
        ):
            matches.append((path, payload))
    if not matches:
        raise DiagnosisError(f"{episode_dir}: no saved as_is test episodes matched the diagnostic strategies")
    return matches


def _episode_hits(
    payload: dict[str, Any],
    label_values: dict[tuple[str, int, str, str], float],
    top_keys: set[tuple[str, int, str, str]],
    expected_rounds: int,
    batch_size: int,
) -> tuple[list[list[tuple[str, int, str, str]]], list[int]]:
    rounds = payload.get("rounds")
    if not isinstance(rounds, list) or len(rounds) != expected_rounds:
        raise DiagnosisError(f"{payload.get('assay_id')}: saved episode has an unexpected round count")
    batches: list[list[tuple[str, int, str, str]]] = []
    hits: list[int] = []
    seen: set[tuple[str, int, str, str]] = set()
    cumulative_hits = 0
    for index, record in enumerate(rounds):
        raw_keys = record.get("batch_keys")
        if not isinstance(raw_keys, list) or len(raw_keys) != batch_size:
            raise DiagnosisError(f"{payload.get('assay_id')}: round {index + 1} has an unexpected batch size")
        batch = [(str(key[0]), int(key[1]), str(key[2]), str(key[3])) for key in raw_keys]
        if len(set(batch)) != len(batch) or any(key in seen for key in batch):
            raise DiagnosisError(f"{payload.get('assay_id')}: saved episode contains duplicate queried keys")
        if any(key not in label_values for key in batch):
            invalid = next(key for key in batch if key not in label_values)
            raise DiagnosisError(f"{payload.get('assay_id')}: saved query key is outside verified pool: {invalid}")
        hit_count = sum(key in top_keys for key in batch)
        cumulative_hits += hit_count
        recorded = record.get("hits_in_top_q")
        if type(recorded) is not int or recorded != cumulative_hits:
            raise DiagnosisError(
                f"{payload.get('assay_id')}: round {index + 1} saved cumulative hit count {recorded!r} "
                f"does not match independent cumulative count {cumulative_hits}"
            )
        batches.append(batch)
        hits.append(hit_count)
        seen.update(batch)
    pool = payload.get("pool")
    if not isinstance(pool, dict) or pool.get("n_intersection") != len(label_values):
        raise DiagnosisError(f"{payload.get('assay_id')}: saved pool intersection count differs from verified join")
    if pool.get("n_scored") != payload.get("_verified_n_scored"):
        raise DiagnosisError(f"{payload.get('assay_id')}: saved scored-pool count differs from verified feature keys")
    return batches, hits


def _ef(hits: int, n_queries: int, q: float) -> float:
    if n_queries < 1:
        raise DiagnosisError("EF cannot be calculated for an empty query set")
    return float((hits / n_queries) / q)


def _mean(values: list[float]) -> float:
    if not values:
        raise DiagnosisError("cannot average an empty episode group")
    return float(sum(values) / len(values))


def _summarize(
    args: argparse.Namespace,
    *,
    inventory: dict[str, Any],
    data_root: Path,
    processed_dir: Path,
    fallback_reason: str | None,
    aggregate_path: Path,
    aggregate: dict[str, Any],
    features: pd.DataFrame,
    labels_ddg: pd.DataFrame,
    labels_function: pd.DataFrame,
    source_checksums: dict[str, str],
    v1_config: dict[str, Any],
    v2_config: dict[str, Any],
) -> dict[str, Any]:
    registered = [
        entry for entry in v1_config["proteins"]["benchmark"]
        if entry["split"] == "test"
    ]
    aggregate_assays = aggregate.get("assays")
    if not isinstance(aggregate_assays, list):
        raise DiagnosisError("reports/loop/aggregated.json is missing its assay inventory")
    aggregate_map = {
        (str(item.get("protein_id")), str(item.get("target")), str(item.get("assay_id"))): item
        for item in aggregate_assays if isinstance(item, dict)
    }
    if len(registered) != len(aggregate_map) or any(
        (str(item["protein_id"]), str(item["target"]), str(item["assay_id"])) not in aggregate_map
        for item in registered
    ):
        raise DiagnosisError("frozen test assignments and saved aggregate assay inventory do not match")

    assay_ids = {str(item["assay_id"]) for item in registered}
    episode_files = _episode_candidates(args.episode_dir, assay_ids)
    expected_seeds = set(range(int(v1_config["seed_base"]), int(v1_config["seed_base"]) + int(v1_config["n_seeds_full"])))
    assay_context: dict[str, dict[str, Any]] = {}
    for assay in registered:
        assay_id = str(assay["assay_id"])
        feature_rows, label_values = _assay_frames(assay, features, labels_ddg, labels_function)
        feature_count = len(feature_rows)
        expected_aggregate = aggregate_map[(str(assay["protein_id"]), str(assay["target"]), assay_id)]
        if feature_count != expected_aggregate.get("n_scored"):
            raise DiagnosisError(
                f"{assay_id}: local feature key count {feature_count} differs from saved aggregate "
                f"n_scored={expected_aggregate.get('n_scored')}"
            )
        if len(label_values) != expected_aggregate.get("n_intersection"):
            raise DiagnosisError(
                f"{assay_id}: verified join size {len(label_values)} differs from saved aggregate "
                f"n_intersection={expected_aggregate.get('n_intersection')}"
            )
        ordered = sorted(label_values)
        # v1's registered objective is maximize for these held-out assays.
        q = float(v1_config["top_q"])
        top_count = max(1, math.ceil(q * len(ordered)))
        top_keys = set(sorted(ordered, key=lambda key: (-label_values[key], key))[:top_count])
        assay_context[assay_id] = {
            "assignment": assay,
            "feature_count": feature_count,
            "label_values": label_values,
            "top_keys": top_keys,
            "n_intersection": len(label_values),
            "expected_aggregate": expected_aggregate,
            "episodes": {},
        }

    seen_episode_keys: set[tuple[str, str, int]] = set()
    episode_sources: list[dict[str, str]] = []
    for path, payload in episode_files:
        assay_id = str(payload["assay_id"])
        strategy = str(payload["strategy"])
        seed = int(payload["seed"])
        key = (assay_id, strategy, seed)
        if key in seen_episode_keys:
            raise DiagnosisError(f"duplicate saved episode for {key}")
        seen_episode_keys.add(key)
        if seed not in expected_seeds:
            raise DiagnosisError(f"{path}: seed {seed} is outside the frozen v1 seed sequence")
        context = assay_context.get(assay_id)
        if context is None:
            raise DiagnosisError(f"{path}: assay is not in the frozen v1 test assignment")
        payload["_verified_n_scored"] = context["feature_count"]
        batches, hits = _episode_hits(
            payload,
            context["label_values"],
            context["top_keys"],
            int(v1_config["rounds"]),
            int(v1_config["batch_size"]),
        )
        pool = payload["pool"]
        expected_pool = context["expected_aggregate"]
        aggregate_pool_fields = {
            "n_scored": "n_scored",
            "n_oracle_labeled": "n_labels",
            "n_intersection": "n_intersection",
        }
        for pool_field, aggregate_field in aggregate_pool_fields.items():
            if pool.get(pool_field) != expected_pool.get(aggregate_field):
                raise DiagnosisError(
                    f"{path}: saved pool.{pool_field}={pool.get(pool_field)!r} differs from aggregate "
                    f"{aggregate_field}={expected_pool.get(aggregate_field)!r}"
                )
        context["episodes"][strategy, seed] = {"batches": batches, "hits": hits}
        episode_sources.append({"path": path.relative_to(ROOT).as_posix(), "sha256": _sha256(path)})

    expected_episode_keys = {
        (str(assay["assay_id"]), strategy, seed)
        for assay in registered for strategy in STRATEGIES for seed in expected_seeds
    }
    missing = sorted(expected_episode_keys - seen_episode_keys)
    extra = sorted(seen_episode_keys - expected_episode_keys)
    if missing or extra:
        raise DiagnosisError(f"saved episode matrix incomplete: missing={missing[:3]}, extra={extra[:3]}")

    q = float(v1_config["top_q"])
    batch_size = int(v1_config["batch_size"])
    round_rows: list[dict[str, Any]] = []
    gap_rows: list[dict[str, Any]] = []
    assay_rows: list[dict[str, Any]] = []
    for assay in registered:
        assay_id = str(assay["assay_id"])
        context = assay_context[assay_id]
        per_strategy: list[dict[str, Any]] = []
        for strategy in STRATEGIES:
            first_rates: list[float] = []
            later_rates: list[float] = []
            first_batch_efs: list[float] = []
            for seed in sorted(expected_seeds):
                episode = context["episodes"][strategy, seed]
                hits = episode["hits"]
                batches = episode["batches"]
                first_rates.append(hits[0] / len(batches[0]))
                later_count = sum(hits[1:])
                later_size = sum(len(batch) for batch in batches[1:])
                later_rates.append(later_count / later_size)
                first_batch_efs.append(_ef(hits[0], len(batches[0]), q))
                for round_index, (batch, hit_count) in enumerate(zip(batches, hits)):
                    round_rows.append({
                        "assay_id": assay_id,
                        "target": str(assay["target"]),
                        "strategy": strategy,
                        "seed": seed,
                        "round_index_zero_based": round_index,
                        "n_queries": len(batch),
                        "hits": hit_count,
                        "hit_rate": hit_count / len(batch),
                    })
            per_strategy.append({
                "strategy": strategy,
                "round0_hit_rate_mean": _mean(first_rates),
                "rounds1_to_5_hit_rate_mean": _mean(later_rates),
                "baseline_first_12_EF_mean": _mean(first_batch_efs),
                "n_episodes": len(expected_seeds),
            })

        stability_gap_rows: list[dict[str, Any]] = []
        if assay["target"] == "stability":
            for strategy in ADAPTIVE_STRATEGIES:
                full_gaps: list[float] = []
                tail_gaps: list[float] = []
                for seed in sorted(expected_seeds):
                    oracle = context["episodes"]["zeroshot_oracle_sign", seed]
                    adaptive = context["episodes"][strategy, seed]
                    oracle_full = _ef(sum(oracle["hits"]), sum(map(len, oracle["batches"])), q)
                    adaptive_full = _ef(sum(adaptive["hits"]), sum(map(len, adaptive["batches"])), q)
                    oracle_tail = _ef(sum(oracle["hits"][1:]), sum(map(len, oracle["batches"][1:])), q)
                    adaptive_tail = _ef(sum(adaptive["hits"][1:]), sum(map(len, adaptive["batches"][1:])), q)
                    full_gaps.append(oracle_full - adaptive_full)
                    tail_gaps.append(oracle_tail - adaptive_tail)
                gap_full = _mean(full_gaps)
                gap_tail = _mean(tail_gaps)
                explained = gap_full - gap_tail
                ratio = explained / gap_full if not math.isclose(gap_full, 0.0, abs_tol=1e-15) else None
                row = {
                    "assay_id": assay_id,
                    "strategy": strategy,
                    "oracle_sign_minus_adaptive_EF_gap_full_budget": gap_full,
                    "oracle_sign_minus_adaptive_EF_gap_excluding_round0": gap_tail,
                    "gap_reduction_attributed_to_round0": explained,
                    "fraction_of_full_gap_reduced": ratio,
                    "n_seed_pairs": len(expected_seeds),
                }
                gap_rows.append(row)
                stability_gap_rows.append(row)
        assay_rows.append({
            "assay_id": assay_id,
            "protein_id": str(assay["protein_id"]),
            "target": str(assay["target"]),
            "n_scored": context["feature_count"],
            "n_oracle_labels": int(context["expected_aggregate"]["n_labels"]),
            "n_intersection": context["n_intersection"],
            "top_q_count": len(context["top_keys"]),
            "n_seeds": len(expected_seeds),
            "strategy_summaries": per_strategy,
            "stability_gap_summaries": stability_gap_rows,
        })

    stability_rows = [row for row in assay_rows if row["target"] == "stability"]
    full_adaptive = [next(row for row in item["strategy_summaries"] if row["strategy"] == "adaptive_full") for item in stability_rows]
    mean_round0 = _mean([float(row["round0_hit_rate_mean"]) for row in full_adaptive])
    mean_later = _mean([float(row["rounds1_to_5_hit_rate_mean"]) for row in full_adaptive])
    full_gap_reductions = [row["gap_reduction_attributed_to_round0"] for row in gap_rows if row["strategy"] == "adaptive_full"]
    mean_gap_reduction = _mean([float(value) for value in full_gap_reductions])
    lower_round0 = mean_round0 < mean_later
    positive_gap_reduction = mean_gap_reduction > 0.0
    if lower_round0 and positive_gap_reduction:
        verdict = "H1 supported"
    elif not lower_round0 and not positive_gap_reduction:
        verdict = "H1 not supported"
    else:
        verdict = "H1 mixed"

    episode_sources.sort(key=lambda item: item["path"])
    episode_manifest_sha = hashlib.sha256(_canonical_json(episode_sources)).hexdigest()
    source_artifact_checksums = {
        "reports/loop/aggregated.json": _sha256(aggregate_path),
        "saved_episode_manifest": episode_manifest_sha,
    }
    return {
        "schema_version": 1,
        "data_origin": "REAL",
        "analysis_scope": "read-only diagnosis from saved v1 test episodes; exploratory because these assays have been seen",
        "data_root": str(data_root),
        "processed_dir": str(processed_dir),
        "data_root_fallback_reason": fallback_reason,
        "dataset_ids": sorted(assay_ids),
        "dataset_checksums": dict(sorted(source_checksums.items())),
        "source_artifact_checksums": dict(sorted(source_artifact_checksums.items())),
        "source_episode_count": len(episode_sources),
        "source_episode_manifest_sha256": episode_manifest_sha,
        "source_episode_sha256": episode_sources,
        "v1_config_hash": aggregate.get("config_hash"),
        "diagnosis_rule": {
            "round0_vs_later": "macro-average per-assay mean seed hit rate for the first 12-query block versus all later blocks",
            "gap_definition": "zeroshot_oracle_sign EF minus adaptive EF, computed at full budget and again using only rounds 1-5 with that tail's own query count",
            "round0_gap_contribution": "full-budget gap minus rounds-1-to-5-only gap",
            "supported": "round0 adaptive_full hit rate is lower than rounds 1-5 and the macro-mean adaptive_full gap reduction attributed to round0 is positive",
            "not_supported": "round0 adaptive_full hit rate is not lower than rounds 1-5 and the macro-mean gap reduction attributed to round0 is not positive",
            "otherwise": "mixed",
            "h1_verdict": verdict,
        },
        "h1_summary": {
            "stability_assay_count": len(stability_rows),
            "adaptive_full_round0_hit_rate_macro_mean": mean_round0,
            "adaptive_full_rounds1_to_5_hit_rate_macro_mean": mean_later,
            "adaptive_full_oracle_gap_reduction_macro_mean": mean_gap_reduction,
            "round0_hit_rate_lower_than_later": lower_round0,
            "round0_gap_reduction_positive": positive_gap_reduction,
        },
        "assays": assay_rows,
        "round_metrics": round_rows,
        "stability_gap_metrics": gap_rows,
    }


def render_markdown(result: dict[str, Any]) -> str:
    summary = result["h1_summary"]
    lines = [
        "# V2 Diagnosis: H1 Cold-Start Tax",
        "",
        "This report is generated from `reports/loop/v2/diagnosis_v2.json`; it reads saved v1 episodes and verified real label/feature tables only. No v1 evaluation was rerun and no v1 artifact was changed. Because the v1 held-out assays were already examined, this diagnosis is exploratory and is not confirmatory v2 evidence.",
        "",
        f"**Verdict: {result['diagnosis_rule']['h1_verdict']}.**",
        "",
        "## Predeclared rule",
        "",
        "The rule is evaluated by macro-averaging per-assay seed means. H1 is supported only when both the first-block adaptive hit rate is lower than the later-block rate and the mean oracle-sign EF gap decreases when the first block is removed. H1 is not supported only when neither condition holds; all other cases are mixed. The metric definitions and the rule are stored in the JSON artifact.",
        "",
        "## Summary",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| Stability assays | {summary['stability_assay_count']} |",
        f"| adaptive_full first-block hit rate | {summary['adaptive_full_round0_hit_rate_macro_mean']:.6f} |",
        f"| adaptive_full later-block hit rate | {summary['adaptive_full_rounds1_to_5_hit_rate_macro_mean']:.6f} |",
        f"| Oracle-sign EF gap reduction attributed to first block | {summary['adaptive_full_oracle_gap_reduction_macro_mean']:.6f} |",
        "",
        "## Per-assay round-zero and baseline summary",
        "",
        "The baseline first-block EF is calculated from the saved first batch and the verified scored∩labelled pool. Values are reported per assay; strategy selection and labels were not recomputed by rerunning the simulator.",
        "",
        "| Target | Assay | Strategy | First-block hit rate | Later-block hit rate | Baseline first-block EF |",
        "|---|---|---|---:|---:|---:|",
    ]
    for assay in result["assays"]:
        for row in assay["strategy_summaries"]:
            lines.append(
                f"| {assay['target']} | {assay['assay_id']} | {row['strategy']} | "
                f"{row['round0_hit_rate_mean']:.6f} | {row['rounds1_to_5_hit_rate_mean']:.6f} | "
                f"{row['baseline_first_12_EF_mean']:.6f} |"
            )
    lines.extend([
        "",
        "## Stability oracle-sign gap with and without the first block",
        "",
        "The gap is `zeroshot_oracle_sign EF - adaptive EF`. The tail calculation uses only the later saved batches and normalizes by their own query count; the attributed first-block reduction is the full-budget gap minus that tail gap.",
        "",
        "| Assay | Strategy | Full-budget EF gap | Later-block-only EF gap | Gap reduction attributed to first block | Fraction of full gap reduced |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for row in result["stability_gap_metrics"]:
        fraction = "undefined" if row["fraction_of_full_gap_reduced"] is None else f"{row['fraction_of_full_gap_reduced']:.6f}"
        lines.append(
            f"| {row['assay_id']} | {row['strategy']} | "
            f"{row['oracle_sign_minus_adaptive_EF_gap_full_budget']:.6f} | "
            f"{row['oracle_sign_minus_adaptive_EF_gap_excluding_round0']:.6f} | "
            f"{row['gap_reduction_attributed_to_round0']:.6f} | {fraction} |"
        )
    lines.extend([
        "",
        "## Integrity checks and provenance",
        "",
        f"The script checked the saved pool counts, every queried key, every round hit count, and the scored∩labelled join for all {result['source_episode_count']} selected episode files. The source episode manifest SHA-256 is `{result['source_episode_manifest_sha256']}`. Dataset checksums and the complete per-episode source checksum list are in the JSON artifact.",
        "",
        "Predictions are computational hypotheses, not experimental findings.",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", help="data root containing processed/, or the processed/ directory itself")
    parser.add_argument("--inventory", type=Path, default=ROOT / "docs/loop/DATA_INVENTORY.json")
    parser.add_argument("--aggregate", type=Path, default=ROOT / "reports/loop/aggregated.json")
    parser.add_argument("--episode-dir", type=Path, default=ROOT / "reports/loop/episodes")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/loop/v2/diagnosis_v2.json")
    parser.add_argument("--markdown", type=Path, default=ROOT / "docs/loop/v2/V2_DIAGNOSIS.md")
    args = parser.parse_args(argv)

    inventory = _read_json(args.inventory)
    if inventory.get("data_origin") != "REAL":
        raise DiagnosisError("the inventory must declare data_origin REAL")
    data_root, processed_dir, fallback_reason = _resolve_data_root(args.data_root, inventory)
    aggregate = _read_json(args.aggregate)
    if aggregate.get("data_origin") != "REAL":
        raise DiagnosisError("the v1 aggregate must declare data_origin REAL")
    features, labels_ddg, labels_function, checksums = _load_frames(processed_dir, inventory)
    v1_config = load_config()
    v2_config = load_v2_config()
    result = _summarize(
        args,
        inventory=inventory,
        data_root=data_root,
        processed_dir=processed_dir,
        fallback_reason=fallback_reason,
        aggregate_path=args.aggregate,
        aggregate=aggregate,
        features=features,
        labels_ddg=labels_ddg,
        labels_function=labels_function,
        source_checksums=checksums,
        v1_config=v1_config,
        v2_config=v2_config,
    )
    result["v2_config_hash"] = hashlib.sha256(
        (ROOT / "configs/loop_v2.yaml").read_bytes()
    ).hexdigest()
    result["v2_config_parameters_used"] = {
        "min_labels_for_posterior_update": v2_config["min_labels_for_posterior_update"],
        "direction_resolve_p": v2_config["direction_resolve_p"],
        "em": v2_config["em"],
        "loo_min_labels": v2_config["loo_min_labels"],
        "inflation_clip": v2_config["inflation_clip"],
        "interval_nominal": v2_config["interval_nominal"],
        "strategy_defaults": v2_config["strategy_defaults"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(_canonical_json(result))
    args.markdown.write_text(render_markdown(result), encoding="utf-8")
    print(json.dumps({
        "diagnosis_json": str(args.output),
        "diagnosis_markdown": str(args.markdown),
        "source_episode_count": result["source_episode_count"],
        "h1_verdict": result["diagnosis_rule"]["h1_verdict"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DiagnosisError as exc:
        print(f"loop_v2_diagnose: {exc}", file=sys.stderr)
        raise SystemExit(2)
