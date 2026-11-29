#!/usr/bin/env python3
"""Apply registered source mutants in temporary copies and require test kills."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LOOP_SOURCE = ROOT / "src/xynapse/loop"
MUTATION_TESTS = ROOT / "tests/loop"
DEFAULT_OUTPUT = ROOT / "reports/loop/mutation_check.json"


class MutationHarnessError(RuntimeError):
    """The mutation harness could not run or a mutant survived."""


MUTANTS: tuple[dict[str, Any], ...] = (
    {
        "name": "UCB sign",
        "path": "acquire.py",
        "old": "scores = sign * prediction.mean + beta * std",
        "new": "scores = -sign * prediction.mean + beta * std",
        "tests": ("tests/loop/test_acquire.py::test_ucb_zero_bonus_selects_planted_argmax_and_argmin",),
    },
    {
        "name": "Minimize sign",
        "path": "acquire.py",
        "old": "    sign = 1.0 if objective == \"maximize\" else -1.0\n    position_counts: dict[int, int] = {}\n    remaining = set(candidate_indices)",
        "new": "    sign = 1.0\n    position_counts: dict[int, int] = {}\n    remaining = set(candidate_indices)",
        "tests": (
            "tests/loop/test_acquire.py::test_ucb_zero_bonus_selects_planted_argmax_and_argmin",
            "tests/loop/test_acquire.py::test_maximize_and_negated_minimize_have_objective_symmetry",
        ),
    },
    {
        "name": "Position off-by-one",
        "path": "schema.py",
        "old": "position = int(position_text)",
        "new": "position = int(position_text) - 1",
        "tests": ("tests/loop/test_mutation_keys.py::test_positions_are_one_based_and_boundary_positions_round_trip",),
    },
    {
        "name": "Labeled-key leakage",
        "path": "acquire.py",
        "old": "candidate_indices = [index for index, key in enumerate(keys) if key not in labeled]",
        "new": "candidate_indices = list(range(len(keys)))",
        "tests": ("tests/loop/test_acquire.py::test_labeled_candidate_is_never_returned_even_when_it_has_the_best_score",),
    },
    {
        "name": "Oracle leakage",
        "path": "oracle.py",
        "old": """        if name in SealedOracle._FORBIDDEN_NAMES:
            raise AttributeError(f\"SealedOracle does not expose {name!r}\")
        return object.__getattribute__(self, name)""",
        "new": "        return object.__getattribute__(self, name)",
        "tests": ("tests/loop/test_oracle.py::test_oracle_exposes_only_sorted_keys_and_explicit_query_results",),
    },
    {
        "name": "No pool standardization",
        "path": "features.py",
        "old": "standardized = (raw - self.mean_) / self.scale_",
        "new": "standardized = raw.copy()",
        "tests": ("tests/loop/test_features.py::test_feature_design_splits_anchors_and_reports_pool_median_imputation",),
    },
    {
        "name": "Wrong variance",
        "path": "acquire.py",
        "old": "            else:\n                scores = std\n            chosen = min(eligible, key=lambda index: (-float(scores[index]), keys[index]))",
        "new": "            else:\n                scores = np.sqrt(epistemic + sigma2)\n            chosen = min(eligible, key=lambda index: (-float(scores[index]), keys[index]))",
        "tests": ("tests/loop/test_acquire.py::test_explore_selection_scores_use_epistemic_std_and_updates_covariance",),
    },
    {
        "name": "No stable tie-break",
        "path": "acquire.py",
        "old": "chosen = min(eligible, key=lambda index: (-float(scores[index]), keys[index]))",
        "new": "chosen = min(eligible, key=lambda index: -float(scores[index]))",
        "tests": ("tests/loop/test_acquire.py::test_equal_scores_use_stable_mutation_key_across_pool_permutations",),
    },
    {
        "name": "Direction state flipped",
        "path": "direction.py",
        "old": "elif ci_low > 0.0:",
        "new": "elif ci_low < 0.0:",
        "tests": ("tests/loop/test_direction.py::test_positive_and_inverted_assay_relations_resolve_deterministically",),
    },
    {
        "name": "EF objective swapped",
        "path": "metrics.py",
        "old": "sign = 1.0 if objective == \"maximize\" else -1.0",
        "new": "sign = -1.0 if objective == \"maximize\" else 1.0",
        "tests": ("tests/loop/test_metrics.py::test_top_q_and_enrichment_factor_match_hand_computation_both_objectives",),
    },
    {
        "name": "No position cap",
        "path": "acquire.py",
        "old": """            eligible = [
                index for index in remaining
                if position_counts.get(positions[index], 0) < max_per_position
            ]""",
        "new": """            eligible = [
                index for index in remaining
                if True
            ]""",
        "tests": ("tests/loop/test_acquire.py::test_batch_size_excludes_labeled_duplicates_and_respects_position_cap",),
    },
    {
        "name": "No covariance update",
        "path": "acquire.py",
        "old": """            phi = matrix[chosen]
            sigma_phi = covariance @ phi
            denominator = sigma2 + float(phi @ sigma_phi)
            if not math.isfinite(denominator) or denominator <= 0.0:
                raise AcquisitionError(f\"posterior update denominator is invalid for candidate {key}\")
            covariance -= np.outer(sigma_phi, sigma_phi) / denominator
            covariance = (covariance + covariance.T) * 0.5
            candidate_projection = matrix @ sigma_phi
            epistemic -= (candidate_projection * candidate_projection) / denominator""",
        "new": "            pass",
        "tests": ("tests/loop/test_acquire.py::test_explore_selection_scores_use_epistemic_std_and_updates_covariance",),
    },
)


def _hash_tree(paths: tuple[Path, ...]) -> str:
    digest = hashlib.sha256()
    files = sorted(path for base in paths for path in base.rglob("*") if path.is_file())
    for path in files:
        relative = path.relative_to(ROOT).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _run_mutant(mutant: dict[str, Any], timeout_seconds: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="xynapse-loop-mutant-") as temporary:
        temporary_root = Path(temporary)
        package_root = temporary_root / "src/xynapse"
        package_root.mkdir(parents=True)
        shutil.copy2(ROOT / "src/xynapse/__init__.py", package_root / "__init__.py")
        shutil.copytree(LOOP_SOURCE, package_root / "loop")
        source_path = package_root / "loop" / str(mutant["path"])
        source = source_path.read_text(encoding="utf-8")
        old = str(mutant["old"])
        if source.count(old) != 1:
            raise MutationHarnessError(
                f"{mutant['name']}: expected exactly one mutation target in {mutant['path']}, found {source.count(old)}"
            )
        source_path.write_text(source.replace(old, str(mutant["new"]), 1), encoding="utf-8")

        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join(
            (str(temporary_root / "src"), str(ROOT / "src"), str(ROOT))
        )
        environment["PYTHONHASHSEED"] = "0"
        command = [
            sys.executable, "-m", "pytest", "-q", "--tb=short", "-c", os.devnull,
            "--rootdir", str(ROOT), *mutant["tests"],
        ]
        try:
            completed = subprocess.run(
                command, cwd=ROOT, env=environment, capture_output=True, text=True,
                timeout=timeout_seconds, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise MutationHarnessError(f"{mutant['name']}: focused tests exceeded {timeout_seconds}s") from exc

        output = completed.stdout + completed.stderr
        summary_match = re.search(r"(?m)^FAILED\s+[^\n]+", output)
        summary = summary_match.group(0).strip() if summary_match else ""
        killed = completed.returncode != 0 and bool(summary)
        if completed.returncode != 0 and not killed:
            raise MutationHarnessError(
                f"{mutant['name']}: subprocess failed without a test assertion failure; output:\n{output[-4000:]}"
            )
        return {
            "mutant": mutant["name"],
            "source_file": f"src/xynapse/loop/{mutant['path']}",
            "tests": list(mutant["tests"]),
            "killed": killed,
            "test_summary": summary,
            "exit_code": completed.returncode,
            "failure_excerpt": output[-2500:] if killed else "",
        }


def _git_value(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def run_mutation_check(root: Path = ROOT, output_path: Path = DEFAULT_OUTPUT, timeout_seconds: int = 180) -> dict[str, Any]:
    if not LOOP_SOURCE.is_dir() or not MUTATION_TESTS.is_dir():
        raise MutationHarnessError("source loop package or tests/loop directory is missing")
    aggregate_path = root / "reports/loop/aggregated.json"
    try:
        aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MutationHarnessError(f"{aggregate_path}: cannot read real release provenance: {exc}") from exc
    if aggregate.get("data_origin") != "REAL":
        raise MutationHarnessError(f"{aggregate_path}: expected the verified REAL benchmark context")

    results = [_run_mutant(mutant, timeout_seconds) for mutant in MUTANTS]
    killed_count = sum(bool(result["killed"]) for result in results)
    payload = {
        "schema_version": 1,
        "artifact_kind": "source_mutation_test",
        "data_origin": "REAL",
        "data_origin_note": (
            "REAL identifies the verified release provenance attached for repository auditing. "
            "Mutation tests use test-only fixtures and this artifact stores no assay measurements or synthetic outputs."
        ),
        "dataset_ids": sorted(aggregate["dataset_ids"]),
        "dataset_checksums": dict(sorted(aggregate["dataset_checksums"].items())),
        "config_hash": aggregate["config_hash"],
        "tested_git_sha": _git_value("rev-parse", "HEAD"),
        "working_tree_dirty": bool(_git_value("status", "--porcelain")),
        "source_tree_sha256": _hash_tree((LOOP_SOURCE, MUTATION_TESTS)),
        "mutants": results,
        "summary": {"killed": killed_count, "survived": len(results) - killed_count, "total": len(results)},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if killed_count != len(results):
        survivors = [result["mutant"] for result in results if not result["killed"]]
        raise MutationHarnessError(f"surviving mutants: {survivors}; results written to {output_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root containing real release provenance")
    parser.add_argument("--out", type=Path, default=None, help="mutation result JSON path; defaults to reports/loop/mutation_check.json")
    parser.add_argument("--timeout-per-mutant", type=int, default=180, help="per-mutant focused-test timeout in seconds")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_path = args.out if args.out is not None else args.root / "reports/loop/mutation_check.json"
    try:
        result = run_mutation_check(args.root, output_path, args.timeout_per_mutant)
    except (MutationHarnessError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    summary = result["summary"]
    print(f"Mutation check complete: {summary['killed']}/{summary['total']} killed; result: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
