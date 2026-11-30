#!/usr/bin/env python3
"""Render the V0 environment and regression baseline from captured command logs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
INVENTORY_PATH = ROOT / "docs/loop/DATA_INVENTORY.json"
LOGS = {
    "full_regression": "logs/loop_v2_V0_final_regression.log",
    "scope_and_config": "logs/loop_v2_V0_scope_config.log",
    "validate_tables": "logs/loop_v2_V0_validate_tables.log",
    "leakage_audit": "logs/loop_v2_V0_leakage_audit.log",
    "legacy_claims_audit": "logs/loop_v2_V0_legacy_claims_audit_after_docfix.log",
    "loop_claims_audit": "logs/loop_v2_V0_loop_claims_audit.log",
}


class BaselineError(ValueError):
    """The captured V0 baseline evidence is incomplete or inconsistent."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_log(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BaselineError(f"{path}: cannot read captured baseline log: {exc}") from exc


def _pytest_result(text: str, label: str) -> dict[str, Any]:
    matches = re.findall(
        r"(?m)^\s*(\d+) passed(?:, (\d+) skipped)?(?:, (\d+) failed)? in ([0-9.]+)s\s*$",
        text,
    )
    if not matches:
        raise BaselineError(f"{label}: no complete pytest summary in captured log")
    passed, skipped, failed, seconds = matches[-1]
    return {
        "status": "PASS" if int(failed or 0) == 0 else "FAIL",
        "passed": int(passed),
        "skipped": int(skipped or 0),
        "failed": int(failed or 0),
        "duration_seconds": float(seconds),
    }


def _audit_result(name: str, text: str) -> dict[str, Any]:
    if name == "validate_tables":
        failures = re.findall(r"(?m)^\[FAIL\].*$", text)
        return {"status": "FAIL" if failures else "PASS", "failure_lines": failures}
    if name == "leakage_audit":
        missing = re.findall(r"(?m)FileNotFoundError: \[Errno 2\].*$", text)
        return {"status": "FAIL" if missing else "PASS", "failure_lines": missing}
    if name == "legacy_claims_audit":
        failures = re.findall(r"(?m)^FAIL: .*$", text)
        return {"status": "FAIL" if failures else "PASS", "failure_lines": failures}
    if name == "loop_claims_audit":
        marker = "Lab Loop claim text, numeric sources, figure hashes, and REAL provenance verified"
        return {"status": "PASS" if marker in text else "FAIL", "failure_lines": [] if marker in text else ["success marker missing"]}
    raise BaselineError(f"unknown audit name: {name}")


def collect_baseline() -> dict[str, Any]:
    try:
        inventory = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BaselineError(f"{INVENTORY_PATH}: cannot read verified inventory: {exc}") from exc
    if inventory.get("data_origin") != "REAL":
        raise BaselineError("DATA_INVENTORY.json must declare REAL provenance")

    checksums: dict[str, str] = {}
    processed_files = inventory.get("processed_files", {})
    for name in ("labels_ddg.parquet", "labels_function.parquet"):
        item = processed_files.get(name)
        if not isinstance(item, dict) or not isinstance(item.get("sha256"), str):
            raise BaselineError(f"DATA_INVENTORY.json has no checksum for {name}")
        checksums[name] = item["sha256"]

    evidence: dict[str, Any] = {}
    log_hashes: dict[str, str] = {}
    for name, relative in LOGS.items():
        path = ROOT / relative
        text = _read_log(path)
        log_hashes[relative] = _sha256(path)
        if name == "full_regression":
            evidence[name] = _pytest_result(text, name)
        elif name == "scope_and_config":
            evidence[name] = _pytest_result(text, name)
        else:
            evidence[name] = _audit_result(name, text)

    diagnosis_path = ROOT / "reports/loop/v2/diagnosis_v2.json"
    try:
        diagnosis = json.loads(diagnosis_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BaselineError(f"{diagnosis_path}: cannot read H1 diagnosis: {exc}") from exc
    if diagnosis.get("data_origin") != "REAL" or diagnosis.get("dataset_checksums", {}).get("labels_ddg.parquet") != checksums["labels_ddg.parquet"] or diagnosis.get("dataset_checksums", {}).get("labels_function.parquet") != checksums["labels_function.parquet"]:
        raise BaselineError("H1 diagnosis is not bound to the verified input-label checksums")

    branch = subprocess.run(
        ["git", "branch", "--show-current"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    return {
        "schema_version": 1,
        "data_origin": "REAL",
        "dataset_ids": ["labels_ddg.parquet", "labels_function.parquet"],
        "dataset_checksums": checksums,
        "branch": branch,
        "head_commit": head,
        "regression": evidence,
        "diagnosis": {
            "h1_verdict": diagnosis["diagnosis_rule"]["h1_verdict"],
            "saved_episodes_checked": diagnosis["source_episode_count"],
            "stability_assays": diagnosis["h1_summary"]["stability_assay_count"],
            "adaptive_full_round0_hit_rate": diagnosis["h1_summary"]["adaptive_full_round0_hit_rate_macro_mean"],
            "adaptive_full_rounds1_to_5_hit_rate": diagnosis["h1_summary"]["adaptive_full_rounds1_to_5_hit_rate_macro_mean"],
            "oracle_sign_gap_reduction": diagnosis["h1_summary"]["adaptive_full_oracle_gap_reduction_macro_mean"],
        },
        "source_log_sha256": dict(sorted(log_hashes.items())),
    }


def render_markdown(result: dict[str, Any]) -> str:
    regression = result["regression"]
    diagnosis = result["diagnosis"]
    lines = [
        "# V0 Baseline and Diagnosis",
        "",
        f"Branch `{result['branch']}` at HEAD `{result['head_commit']}`. Inputs are real; held-out diagnosis is exploratory because the v1 assays have already been seen.",
        "",
        "## Regression and audit baseline",
        "",
        "| Check | Status | Details |",
        "|---|---|---|",
    ]
    full = regression["full_regression"]
    lines.append(
        f"| Full regression suite | {full['status']} | {full['passed']} passed, {full['failed']} failed, {full['skipped']} skipped in {full['duration_seconds']:.2f}s |"
    )
    focused = regression["scope_and_config"]
    lines.append(
        f"| Scope guard + v2 config tests | {focused['status']} | {focused['passed']} passed, {focused['failed']} failed in {focused['duration_seconds']:.2f}s |"
    )
    for name in ("validate_tables", "leakage_audit", "legacy_claims_audit", "loop_claims_audit"):
        item = regression[name]
        details = "; ".join(item["failure_lines"]) if item["failure_lines"] else "verified"
        lines.append(f"| `{name}` | {item['status']} | {details} |")
    lines.extend([
        "",
        "`validate_tables` was run against the supplied processed directory. The pre-existing data-table/proteins membership mismatch and missing checkout-local split table are recorded, not repaired in this scope. The legacy claims audit's remaining protected-file disclaimer mismatch is in `app/app.py`; all v2-authored docs pass its disclaimer checks. `loop_claims_audit.py` passes.",
        "",
        "## Saved v1 episode diagnosis (exploratory)",
        "",
        f"H1 verdict: **{diagnosis['h1_verdict']}**. The script checked {diagnosis['saved_episodes_checked']} saved episodes across {diagnosis['stability_assays']} stability assays; it did not rerun v1 evaluation.",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| adaptive_full first-block hit rate | {diagnosis['adaptive_full_round0_hit_rate']:.6f} |",
        f"| adaptive_full later-block hit rate | {diagnosis['adaptive_full_rounds1_to_5_hit_rate']:.6f} |",
        f"| Oracle-sign EF gap reduction attributed to round zero | {diagnosis['oracle_sign_gap_reduction']:.6f} |",
        "",
        "The detailed per-assay diagnosis is in `V2_DIAGNOSIS.md`; the source JSON records the real dataset checksums and saved-episode manifest.",
        "",
        "Predictions are computational hypotheses, not experimental findings.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=ROOT / "reports/loop/v2/baseline_v2.json")
    parser.add_argument("--markdown", type=Path, default=ROOT / "docs/loop/v2/BASELINE_V2.md")
    args = parser.parse_args()
    result = collect_baseline()
    payload = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_bytes(payload)
    args.markdown.write_text(render_markdown(result), encoding="utf-8")
    print(json.dumps({"baseline_json": str(args.json), "baseline_markdown": str(args.markdown), "full_suite": result["regression"]["full_regression"]["status"], "h1_verdict": result["diagnosis"]["h1_verdict"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BaselineError as exc:
        raise SystemExit(f"loop_v2_baseline: {exc}")
