#!/usr/bin/env python3
"""Generate/check the V2 preregistration from committed, pre-result evidence."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from xynapse.loop.v2.config import validate_v2_config
from xynapse.loop.v2.strategies import registered_strategies

CONFIG = ROOT / "configs/loop_v2.yaml"
INVENTORY = ROOT / "docs/loop/v2/DATA_INVENTORY_V2.json"
COMPUTE_PLAN = ROOT / "reports/loop/v2/compute_plan_v4.json"
TIMING = ROOT / "reports/loop/v2/timing_v4.json"
FAMILY_PLAN = ROOT / "reports/loop/v2/family/family_plan.json"
REGISTRATION = ROOT / "reports/loop/v2/preregistration_v2.json"
PREREG_DOC = ROOT / "docs/loop/PREREG_V2.md"
BASE_CONFIG_TAG = "loop-v2-phase-4"
GRID = {
    "ts_scale": [0.7, 1.0, 1.4],
    "ell": [0, 2, 5],
    "position_cap": ["none", 3, 6],
    "prior_tempering": [1.0, 0.5, 0.25],
}
CONDITIONS = ["as_is", "sign_flipped"]
TARGETS = ("stability", "function")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def _git_bytes(*args: str) -> bytes:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True
    )
    return result.stdout


def _base_config(compute_plan: dict[str, Any]) -> dict[str, Any]:
    source = _git_bytes("show", f"{BASE_CONFIG_TAG}:configs/loop_v2.yaml")
    expected = compute_plan["v2_config_sha256"]
    actual = _sha256_bytes(source)
    if actual != expected:
        raise ValueError(
            f"V4 config checksum mismatch: {actual} != registered {expected}"
        )
    base = yaml.safe_load(source.decode("utf-8"))
    current = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    current_base = deepcopy(current)
    current_base.pop("assays", None)
    current_base.pop("evaluation", None)
    if current_base != base:
        raise ValueError(
            "base v2 configuration differs from the committed V4 configuration; "
            "refusing to preregister against an altered baseline"
        )
    return base


def _cluster_assignments(rows: list[dict[str, Any]]) -> tuple[dict[str, str], set[str]]:
    cluster_ids = {str(row["cluster_id"]) for row in rows}
    ordered_clusters = sorted(
        cluster_ids,
        key=lambda cluster: (
            hashlib.sha256(cluster.encode("utf-8")).hexdigest(),
            cluster,
        ),
    )
    n_dev = int(0.30 * len(ordered_clusters))
    if ordered_clusters and n_dev == 0:
        n_dev = 1
    dev_clusters = set(ordered_clusters[:n_dev])
    assignments = {
        str(row["assay_id"]): (
            "D" if str(row["cluster_id"]) in dev_clusters else "C"
        )
        for row in rows
    }
    return assignments, dev_clusters


def _assignments(
    inventory: dict[str, Any], compute_plan: dict[str, Any]
) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    if inventory.get("data_origin") != "REAL":
        raise ValueError("training inventory is not marked REAL")
    rows_all = inventory.get("assays")
    if not isinstance(rows_all, list):
        raise ValueError("training inventory has no assay list")
    assignments: dict[str, dict[str, str]] = {}
    summary: dict[str, Any] = {}
    flat: dict[str, str] = {}
    for target in TARGETS:
        rows = [row for row in rows_all if row.get("target") == target]
        if not rows:
            raise ValueError(f"inventory has no {target} assays")
        assay_ids = [str(row["assay_id"]) for row in rows]
        if len(assay_ids) != len(set(assay_ids)):
            raise ValueError(f"duplicate assay IDs in {target} inventory")
        for row in rows:
            if (
                int(row.get("n_intersection", 0)) < 1
                or int(row.get("n_wt_mismatches", 0)) != 0
                or int(row.get("n_unmatched_label_rows", 0)) != 0
                or float(row.get("label_coverage", 0.0)) != 1.0
            ):
                raise ValueError(
                    f"{target}/{row.get('assay_id')}: inventory is not fully label/pool/WT verified"
                )
        mapping, dev_clusters = _cluster_assignments(rows)
        assignments[target] = dict(sorted(mapping.items()))
        if set(flat).intersection(mapping):
            raise ValueError("assay IDs collide across targets")
        flat.update(mapping)
        cluster_by_assay = {
            str(row["assay_id"]): str(row["cluster_id"]) for row in rows
        }
        if any(
            mapping[left] != mapping[right]
            for left in mapping
            for right in mapping
            if cluster_by_assay[left] == cluster_by_assay[right]
        ):
            raise ValueError(f"{target}: a cluster was split across D and C")
        summary[target] = {
            "assay_count": len(rows),
            "cluster_count": len({str(row["cluster_id"]) for row in rows}),
            "dev_assay_count": sum(stage == "D" for stage in mapping.values()),
            "confirmatory_assay_count": sum(stage == "C" for stage in mapping.values()),
            "dev_cluster_count": len(dev_clusters),
            "confirmatory_cluster_count": len(
                {str(row["cluster_id"]) for row in rows} - dev_clusters
            ),
            "dev_cluster_ids": sorted(dev_clusters),
        }
    if flat != compute_plan.get("assay_assignments"):
        raise ValueError("recomputed D/C assignments differ from the committed V4 plan")
    expected_inventory_sha = _sha256(INVENTORY)
    if compute_plan.get("inventory_artifact_sha256") != expected_inventory_sha:
        raise ValueError("V4 plan does not reference the current committed V1 inventory")
    if summary != compute_plan.get("target_stage_counts"):
        # Compare the registered counts explicitly; V4 may also carry convenience fields.
        for target in TARGETS:
            expected = compute_plan["target_stage_counts"][target]
            actual = summary[target]
            for key in (
                "assay_count", "cluster_count", "dev_assay_count",
                "confirmatory_assay_count", "dev_cluster_count",
            ):
                if actual[key] != expected.get(key):
                    raise ValueError(f"V4 {target} split count mismatch for {key}")
            if actual["dev_cluster_ids"] != sorted(expected.get("dev_cluster_ids", [])):
                raise ValueError(f"V4 {target} dev cluster assignment mismatch")
    return assignments, summary


def _build_config(
    base: dict[str, Any],
    assignments: dict[str, dict[str, str]],
    compute_plan: dict[str, Any],
) -> dict[str, Any]:
    seeds = compute_plan["seed_counts"]
    base["assays"] = assignments
    base["evaluation"] = {
        "n_seeds_dev": int(seeds["dev"]),
        "n_seeds_confirm": int(seeds["confirmatory"]),
        "dev_config_count": 10,
        "conditions": CONDITIONS,
        "primary_metric": "NEF@B",
        "B": int(base["batch_size"]) * int(base["rounds"]),
        "bootstrap_resamples": 2000,
        "bootstrap_seed": int(base["seed_base"]),
        "primary_alpha": 0.05,
        "dev_grid": GRID,
    }
    return validate_v2_config(base, source=str(CONFIG))


def _family_registration(
    family: dict[str, Any], compute_plan: dict[str, Any], batch_size: int
) -> dict[str, Any]:
    if family.get("data_origin") != "REAL":
        raise ValueError("F0 family plan is not marked REAL")
    evidence = family["member_evidence"]
    members: list[dict[str, Any]] = []
    for name in ("TP53", "TP63", "TP73"):
        item = evidence[name]
        members.append({
            "name": name,
            "protein_id": family["member_ids"][name],
            "tier": item["tier"],
            "reason": item["reason"],
            "verified_pool": bool(item.get("verified_pool", False)),
            "training_cohort_member": bool(item.get("training_cohort_member", False)),
            "source_assay_ids": item.get("source_assay_ids", []),
        })
    orientation_candidates = family.get("orientation_demo_candidates", [])
    return {
        "members": members,
        "live_mode_members": family["live_mode_members"],
        "lt_a_members": family["lt_a_members"],
        "lt_a_fresh_evaluation_members": family.get("lt_a_fresh_evaluation_members", []),
        "lt_b_members": family["lt_b_members"],
        "within_family_transfer_pairs": family["transfer_pairs"],
        "fam_n_available": bool(family["negative_control_available"]),
        "fam_n_pairs": family.get("negative_control_pairs", []),
        "fam_o_candidates": orientation_candidates,
        "fam_o_registered": len(orientation_candidates) >= 2,
        "fam_o_exclusion_reason": family.get("orientation_demo_reason"),
        "release_inventory_sha256": family["release_inventory_sha256"],
        "leakage_evidence_sha256": family["leakage_evidence_sha256"],
        "family_plan_sha256": _sha256(FAMILY_PLAN),
        "meta_prior_excluded_ids": family["family_and_pten_ids_excluded_from_meta_prior"],
        "constants": {
            "window": 11,
            "min_window_identity": 0.35,
            "position_shrinkage_m0": 3,
            "tau_F_default": 1.0,
            "tau_F_logsd": 1.5,
            "fam_n_noninferiority_margin_nef": -0.05,
        },
        "metrics": {
            "primary_descriptive": "NEF@B per member/pair and strategy",
            "seed_bootstrap_ci": 0.95,
            "queries_saved_resolution": batch_size,
            "queries_saved_definition": (
                f"B minus the first {batch_size}-query round at which transfer mean hits "
                "reaches the final-round mean hits of v2_full; 0 if not reached"
            ),
            "fam_n_rule": (
                "for each registered PTEN-target/TP53-source pair, gate-on and forced-on, "
                "the lower bound of the 95% seed-bootstrap CI for delta NEF must be >= -0.05"
            ),
            "inferential_tests": "none",
        },
        "seeds": int(compute_plan["seed_counts"]["confirmatory"]),
        "status": "pre-registered descriptive scope; no family results computed",
    }


def _build_registration(
    base: dict[str, Any],
    config: dict[str, Any],
    assignments: dict[str, dict[str, str]],
    split_summary: dict[str, Any],
    inventory: dict[str, Any],
    compute_plan: dict[str, Any],
    timing: dict[str, Any],
    family: dict[str, Any],
    commit_sha: str | None,
    supersedes_commit: str | None,
    amendment_reason: str | None,
) -> dict[str, Any]:
    if timing.get("metrics_computed") != []:
        raise ValueError("V4 timing artifact reports evaluation metrics; registration must stop")
    if timing.get("data_origin") != "REAL":
        raise ValueError("V4 timing artifact is not marked REAL")
    if compute_plan.get("data_origin") != "REAL":
        raise ValueError("V4 compute plan is not marked REAL")
    evaluation = config["evaluation"]
    nominal_budget = int(evaluation["B"])
    below_budget_assays = [
        {
            "target": row["target"],
            "assay_id": row["assay_id"],
            "pool_size": int(row["n_intersection"]),
            "stage": assignments[row["target"]][row["assay_id"]],
        }
        for row in inventory["assays"]
        if int(row["n_intersection"]) < nominal_budget
    ]
    confirmatory_strategies = [
        "v2_full", "v1_full", "v2_ucb", "v2_no_position", "v2_no_meta",
        "v2_no_mixture", "random", "zeroshot_esm_oracle_sign",
        "zeroshot_esm_naive_sign",
    ]
    exploratory_strategies = [
        "v2_full", "v1_full", "random", "zeroshot_esm_oracle_sign",
        "zeroshot_esm_naive_sign",
    ]
    missing_strategies = sorted(
        (set(confirmatory_strategies) | set(exploratory_strategies))
        - set(registered_strategies())
    )
    if missing_strategies:
        raise ValueError(f"registered evaluation strategies are unavailable: {missing_strategies}")
    return {
        "schema_version": 1,
        "data_origin": "REAL",
        "status": (
            "pre-registration amendment; no v2 performance metrics computed"
            if supersedes_commit
            else "pre-registration; no v2 performance metrics computed"
        ),
        "preregistration_commit": commit_sha,
        "supersedes_preregistration_commit": supersedes_commit,
        "amendment_reason": amendment_reason,
        "sources": {
            "training_inventory": {
                "path": "docs/loop/v2/DATA_INVENTORY_V2.json",
                "sha256": _sha256(INVENTORY),
            },
            "v4_compute_plan": {
                "path": "reports/loop/v2/compute_plan_v4.json",
                "sha256": _sha256(COMPUTE_PLAN),
            },
            "v4_timing": {
                "path": "reports/loop/v2/timing_v4.json",
                "sha256": _sha256(TIMING),
            },
            "family_plan": {
                "path": "reports/loop/v2/family/family_plan.json",
                "sha256": _sha256(FAMILY_PLAN),
            },
            "base_config": {
                "path": f"{BASE_CONFIG_TAG}:configs/loop_v2.yaml",
                "sha256": compute_plan["v2_config_sha256"],
            },
        },
        "dataset_ids": sorted(inventory["dataset_checksums"]),
        "assay_ids": inventory["dataset_ids"],
        "dataset_checksums": inventory["dataset_checksums"],
        "assay_assignments": assignments,
        "split_summary": split_summary,
        "plan": {
            "unit_of_analysis": "assay; per-assay mean over seeds",
            "target_assignment": "separately per target, sort unique cluster IDs by sha256(cluster_id), first floor(0.30 * cluster count) clusters to D, remainder C; all assays in a cluster stay together",
            "track_l_anchor": "esm_llr plus label-free residual Tier-1 features; frozen-model outputs excluded because verified grouped OOF anchors are unavailable",
            "primary": {
                "stage": "C",
                "condition": "as_is",
                "metric": evaluation["primary_metric"],
                "ef_budget": nominal_budget,
                "effective_budget_rule": "B_i = min(nominal B, scored-intersection pool size); every registered assay is retained",
                "below_budget_assays": below_budget_assays,
                "top_q": base["top_q"],
                "definition": "NEF@B = EF@B_i / EF_ceiling_i; EF_ceiling_i = min(top_q_count, B_i) / (B_i * q), where B_i = min(B, n_intersection) and q is top_q",
                "comparison": "v2_full minus v1_full_LF on identical Track L pools",
                "baseline_execution_strategy": "v1_full run with Track L features only; report under the analysis label v1_full_LF",
                "v1_determinism": "one v1_full run per assay; v2 uses all registered confirmatory seeds",
                "test": "scipy.stats.wilcoxon(differences, alternative='greater', method='auto') per target; record scipy version and actual exact/approx method; Holm correction across the two targets",
                "alpha": evaluation["primary_alpha"],
                "effect_ci": "95% assay-level bootstrap CI for median paired delta; registered resample count and seed are in config",
                "success_rule": "for each target, Holm-adjusted p < alpha and median paired delta NEF > 0; v2 becomes default only if both targets succeed",
            },
            "dev_tuning": {
                "meta_fit": "leave-cluster-out within D only; runtime exclusion of evaluated protein and cluster",
                "grid": evaluation["dev_grid"],
                "candidate_config_count": evaluation["dev_config_count"],
                "selection": "default plus one-at-a-time alternatives; choose each axis winner by mean NEF@B over D assays in the as_is condition and all dev seeds (ties to default); evaluate one combined config of axis winners",
                "freeze": "write reports/loop/v2/frozen_v2_params.json and commit it before any C evaluation",
            },
            "confirmatory": {
                "meta_fit": "leave-cluster-out over D union C; evaluated assay protein and cluster excluded and asserted at runtime",
                "conditions": evaluation["conditions"],
                "strategies": confirmatory_strategies,
                "seeds": evaluation["n_seeds_confirm"],
                "evaluation_count": "once, after the frozen-parameter commit",
                "exclusion_hashes": "protein and cluster exclusion-set hashes saved in every result JSON",
            },
            "secondary": {
                "label": "exploratory-secondary; not used for default selection",
                "comparisons": ["v2_full vs zeroshot_esm_oracle_sign", "v2_full vs random", "each ablation vs v2_full", "sign_flipped condition"],
                "metrics": ["paired NEF ratios and two-sided Wilcoxon", "orientation-posterior reliability", "interval coverage vs nominal", "direction state vs labels used"],
                "effect_ci": "95% assay-level bootstrap CI",
                "bootstrap_resamples": evaluation["bootstrap_resamples"],
                "bootstrap_seed": evaluation["bootstrap_seed"],
            },
            "exploratory_E": {
                "assays": "v1 held-out six plus PTEN/TP53 case studies, only if the existing verified exploratory inputs are available",
                "label": "exploratory under R13; never confirmatory or a headline",
                "strategies": exploratory_strategies,
                "meta_training": "all permitted training-cohort assays; exclude evaluated protein and cluster",
            },
            "seeds": {
                "dev": evaluation["n_seeds_dev"],
                "confirmatory": evaluation["n_seeds_confirm"],
                "minimum": 10,
                "v1_runs_per_assay": 1,
            },
            "family": _family_registration(
                family, compute_plan, int(base["batch_size"])
            ),
            "citations": [
                "The meta-prior follows the idea of Hsu et al. 2022, Nature Biotechnology, Learning protein fitness models from evolutionary and assay-labeled data.",
                "Parallel Thompson sampling follows the idea of Kandasamy et al. 2018, AISTATS, Parallelised Bayesian Optimisation via Thompson Sampling.",
            ],
            "no_changes_after_registration": "No registered choice changes after the preregistration commit except logged bug fixes that do not alter registered choices.",
            "negative_result_clause": "If the registered improvement rule fails, v1 remains the default and all surfaces state the negative result plainly.",
        },
        "environment": {"scipy_version": importlib.metadata.version("scipy")},
    }


def _render_markdown(registration: dict[str, Any]) -> str:
    plan = registration["plan"]
    primary = plan["primary"]
    split = registration["split_summary"]
    lines = [
        "# Lab Loop v2 preregistered analysis plan",
        "",
        "This file is generated by `scripts/loop_v2_preregister.py` from the committed registration JSON and source inventories. It records choices before any v2 performance result is computed.",
        "",
        f"Registration commit SHA: `{registration['preregistration_commit'] or 'pending; recorded in the immediately following metadata commit'}`.",
        "",
        "## Locked evidence and assignments",
        "",
        f"- Data origin: `{registration['data_origin']}`; source-table dataset IDs: `{json.dumps(registration['dataset_ids'], sort_keys=True)}`; registered assay IDs are frozen in the assignment JSON.",
        f"- Source checksums: `{json.dumps(registration['sources'], sort_keys=True)}`.",
        f"- Track L anchor: {plan['track_l_anchor']}.",
        f"- Assignment rule: {plan['target_assignment']}.",
    ]
    if registration.get("supersedes_preregistration_commit"):
        lines.append(
            f"- This pre-result amendment supersedes `{registration['supersedes_preregistration_commit']}`: {registration['amendment_reason']}"
        )
    for target in TARGETS:
        item = split[target]
        lines.append(
            f"- {target}: {item['assay_count']} assays across {item['cluster_count']} clusters; D={item['dev_assay_count']} assays/{item['dev_cluster_count']} clusters; C={item['confirmatory_assay_count']} assays/{item['confirmatory_cluster_count']} clusters. Full assignment is frozen in `configs/loop_v2.yaml` and `reports/loop/v2/preregistration_v2.json`."
        )
    lines.extend([
        "",
        "## Primary confirmatory test",
        "",
        f"- Unit: {plan['unit_of_analysis']}; stage `{primary['stage']}`; condition `{primary['condition']}`; per target.",
        f"- Metric: {primary['metric']}; nominal B={primary['ef_budget']}; q={primary['top_q']}; effective budget rule: {primary['effective_budget_rule']}; {primary['definition']}; below-budget assays: `{json.dumps(primary['below_budget_assays'], sort_keys=True)}`.",
        f"- Comparison: {primary['comparison']}; baseline execution: `{primary['baseline_execution_strategy']}`.",
        f"- Test: {primary['test']}.",
        f"- Alpha: {primary['alpha']}; effect interval: {primary['effect_ci']}.",
        f"- Success: {primary['success_rule']}.",
        "- Default rule: v2 is selected only if it succeeds for both targets; otherwise v1 remains default.",
        "",
        "## Dev tuning and freeze order",
        "",
        f"- D-only meta-fit: {plan['dev_tuning']['meta_fit']}.",
        f"- Registered grid: `{json.dumps(plan['dev_tuning']['grid'], sort_keys=True)}`.",
        f"- Candidate configurations: {plan['dev_tuning']['candidate_config_count']}; {plan['dev_tuning']['selection']}.",
        f"- Freeze requirement: {plan['dev_tuning']['freeze']}.",
        "- No C performance result may be computed until the frozen-parameter commit exists.",
        "",
        "## Confirmatory and secondary analyses",
        "",
        f"- C evaluation: {plan['confirmatory']['evaluation_count']}; strategies `{json.dumps(plan['confirmatory']['strategies'])}`; conditions `{json.dumps(plan['confirmatory']['conditions'])}`; seeds={plan['confirmatory']['seeds']}.",
        f"- Meta-training and leakage control: {plan['confirmatory']['meta_fit']}; {plan['confirmatory']['exclusion_hashes']}.",
        f"- Secondary results: {plan['secondary']['label']}; comparisons `{json.dumps(plan['secondary']['comparisons'])}`; metrics `{json.dumps(plan['secondary']['metrics'])}`; bootstrap resamples={plan['secondary']['bootstrap_resamples']}, seed={plan['secondary']['bootstrap_seed']}.",
        f"- Exploratory E: {plan['exploratory_E']['assays']}; {plan['exploratory_E']['label']}. Strategies: `{json.dumps(plan['exploratory_E']['strategies'])}`.",
        f"- Seeds: D={plan['seeds']['dev']}, C={plan['seeds']['confirmatory']} (minimum={plan['seeds']['minimum']}); v1 is run once per assay because it is deterministic.",
        "",
        "## Family preregistration (descriptive only)",
        "",
        "Family results never enter Track L, a p-value, or the default-engine decision. No family performance result is computed by this registration step.",
    ])
    family = plan["family"]
    for member in family["members"]:
        freshness = "exploratory/source-only" if member["name"] == "TP53" else "not eligible while quarantined/unverified"
        lines.append(
            f"- {member['name']} (`{member['protein_id']}`): tier `{member['tier']}`; {freshness}; verified pool={member['verified_pool']}; reason: {member['reason']}"
        )
    lines.extend([
        f"- FAM-live members: `{json.dumps(family['live_mode_members'])}`; LT-A: `{json.dumps(family['lt_a_members'])}`; fresh LT-A targets: `{json.dumps(family['lt_a_fresh_evaluation_members'])}`; LT-B: `{json.dumps(family['lt_b_members'])}`.",
        f"- Within-family transfer pairs: `{json.dumps(family['within_family_transfer_pairs'])}`; no additional pair may be added after registration.",
        f"- FAM-N registered PTEN-target/TP53-source pairs: `{json.dumps(family['fam_n_pairs'], sort_keys=True)}`; available={family['fam_n_available']}; non-inferiority rule: {family['metrics']['fam_n_rule']}.",
        f"- FAM-O registered={family['fam_o_registered']}; candidates=`{json.dumps(family['fam_o_candidates'])}`; reason: {family['fam_o_exclusion_reason']}.",
        f"- Alignment/transfer constants: `{json.dumps(family['constants'], sort_keys=True)}`; window identity gate uses window={family['constants']['window']} and minimum identity={family['constants']['min_window_identity']}; source-position shrinkage m0={family['constants']['position_shrinkage_m0']}; tau_F log-normal hyperprior default={family['constants']['tau_F_default']}, log-SD={family['constants']['tau_F_logsd']}.",
        f"- Family seeds={family['seeds']}; per-member/pair metric={family['metrics']['primary_descriptive']}; seed-bootstrap CI={family['metrics']['seed_bootstrap_ci']}; queries-saved rule: {family['metrics']['queries_saved_definition']}; inferential tests: {family['metrics']['inferential_tests']}.",
        f"- Release inventory SHA-256: `{family['release_inventory_sha256']}`; leakage evidence SHA-256: `{family['leakage_evidence_sha256']}`. TP63/TP73 release files remain unverified-by-source and quarantined; they are excluded from result artifacts.",
        "",
        "## Fixed interpretation and citations",
        "",
        f"- {plan['negative_result_clause']}",
        f"- {plan['no_changes_after_registration']}",
        f"- {plan['citations'][0]}",
        f"- {plan['citations'][1]}",
        "",
        "No result values are present in this preregistration. Evaluation scripts must refuse to run until this registration and the D/C assignments are committed.",
        "",
    ])
    return "\n".join(lines)


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(content)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _generated(
    commit_sha: str | None,
    supersedes_commit: str | None = None,
    amendment_reason: str | None = None,
) -> tuple[str, str, str, dict[str, Any]]:
    inventory = _read_json(INVENTORY)
    compute_plan = _read_json(COMPUTE_PLAN)
    timing = _read_json(TIMING)
    family = _read_json(FAMILY_PLAN)
    base = _base_config(compute_plan)
    assignments, summary = _assignments(inventory, compute_plan)
    config = _build_config(base, assignments, compute_plan)
    registration = _build_registration(
        base, config, assignments, summary, inventory, compute_plan,
        timing, family, commit_sha, supersedes_commit, amendment_reason,
    )
    config_text = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    registration_text = json.dumps(
        registration, indent=2, sort_keys=True, ensure_ascii=False
    ) + "\n"
    markdown = _render_markdown(registration)
    return config_text, registration_text, markdown, registration


def _outputs() -> tuple[tuple[Path, str], ...]:
    existing_commit: str | None = None
    supersedes_commit: str | None = None
    amendment_reason: str | None = None
    if REGISTRATION.exists():
        current = _read_json(REGISTRATION)
        existing_commit = current.get("preregistration_commit")
        supersedes_commit = current.get("supersedes_preregistration_commit")
        amendment_reason = current.get("amendment_reason")
    config_text, json_text, markdown, _ = _generated(
        existing_commit, supersedes_commit, amendment_reason
    )
    return (
        (CONFIG, config_text),
        (REGISTRATION, json_text),
        (PREREG_DOC, markdown),
    )


def _check() -> None:
    mismatches = []
    for path, expected in _outputs():
        if not path.exists() or path.read_text(encoding="utf-8") != expected:
            mismatches.append(str(path.relative_to(ROOT)))
    if mismatches:
        raise SystemExit("generated preregistration is stale/missing: " + ", ".join(mismatches))
    print("V2 preregistration outputs match committed sources; no results were computed.")


def _write() -> None:
    for path, content in _outputs():
        _atomic_write(path, content)
    print("Wrote V2 assignments and preregistration; no results were computed.")


def _amend_before_results(reason: str) -> None:
    current = _read_json(REGISTRATION)
    previous_commit = current.get("preregistration_commit")
    if not isinstance(previous_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", previous_commit):
        raise SystemExit("cannot amend without a committed preregistration SHA")
    if current.get("supersedes_preregistration_commit"):
        raise SystemExit("this preregistration has already been amended")
    if not reason.strip():
        raise SystemExit("amendment reason must be non-empty")
    result_paths = (
        ROOT / "reports/loop/v2/dev_tuning.json",
        ROOT / "reports/loop/v2/frozen_v2_params.json",
        ROOT / "reports/loop/v2/aggregated_confirmatory.json",
        ROOT / "reports/loop/v2/exploratory_E.json",
    )
    if any(path.exists() for path in result_paths):
        raise SystemExit("cannot amend preregistration after any registered result artifact exists")
    for directory in (
        ROOT / "reports/loop/v2/checkpoints/dev",
        ROOT / "reports/loop/v2/checkpoints/confirmatory",
        ROOT / "reports/loop/v2/episodes/dev",
        ROOT / "reports/loop/v2/episodes/confirmatory",
    ):
        if directory.exists() and next(directory.iterdir(), None) is not None:
            raise SystemExit(f"cannot amend preregistration after result blocks exist in {directory}")
    config_text, json_text, markdown, _ = _generated(
        None, previous_commit, reason.strip()
    )
    if CONFIG.read_text(encoding="utf-8") != config_text:
        raise SystemExit("config differs from registered assignments; refusing amendment")
    for path, content in (
        (CONFIG, config_text), (REGISTRATION, json_text), (PREREG_DOC, markdown)
    ):
        _atomic_write(path, content)
    print(f"Prepared a pre-result amendment superseding {previous_commit}; no results were computed.")


def _record_commit(commit_sha: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", commit_sha):
        raise SystemExit("--record-commit requires a full 40-character commit SHA")
    head = _git_bytes("rev-parse", "HEAD").decode().strip()
    if head != commit_sha:
        raise SystemExit(f"HEAD ({head}) is not the requested preregistration commit")
    _git_bytes("show", f"{commit_sha}:docs/loop/PREREG_V2.md")
    current = _read_json(REGISTRATION)
    if current.get("preregistration_commit") not in (None, commit_sha):
        raise SystemExit("registration already records a different source commit")
    supersedes_commit = current.get("supersedes_preregistration_commit")
    amendment_reason = current.get("amendment_reason")
    _, _, _, expected = _generated(None, supersedes_commit, amendment_reason)
    expected["preregistration_commit"] = None
    comparable = deepcopy(current)
    comparable["preregistration_commit"] = None
    if comparable != expected:
        raise SystemExit("registration contents differ from current preregistration inputs")
    config_text, json_text, markdown, _ = _generated(
        commit_sha, supersedes_commit, amendment_reason
    )
    if CONFIG.read_text(encoding="utf-8") != config_text:
        raise SystemExit("config differs from the registered assignment/config output")
    _atomic_write(REGISTRATION, json_text)
    _atomic_write(PREREG_DOC, markdown)
    print(f"Recorded preregistration source commit {commit_sha}; no results were computed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true", help="write deterministic preregistration outputs")
    group.add_argument("--check", action="store_true", help="check outputs without writing")
    group.add_argument("--record-commit", metavar="SHA", help="record the committed preregistration source SHA")
    group.add_argument(
        "--amend-before-results", metavar="REASON",
        help="prepare a logged pre-result amendment and supersede the current preregistration",
    )
    args = parser.parse_args()
    if args.write:
        _write()
    elif args.check:
        _check()
    elif args.amend_before_results:
        _amend_before_results(args.amend_before_results)
    else:
        _record_commit(args.record_commit)


if __name__ == "__main__":
    main()
