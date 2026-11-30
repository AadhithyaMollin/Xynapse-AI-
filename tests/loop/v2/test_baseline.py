from __future__ import annotations

from scripts.loop_v2_baseline import BaselineError, _audit_result, _pytest_result


def test_pytest_summary_parser_reads_counts_and_runtime() -> None:
    result = _pytest_result("267 passed in 41.22s\n", "fixture")
    assert result == {
        "status": "PASS",
        "passed": 267,
        "skipped": 0,
        "failed": 0,
        "duration_seconds": 41.22,
    }


def test_pytest_summary_parser_rejects_missing_summary() -> None:
    try:
        _pytest_result("pytest collection failed\n", "fixture")
    except BaselineError as exc:
        assert "no complete pytest summary" in str(exc)
    else:
        raise AssertionError("missing pytest summary was accepted")


def test_audit_parser_preserves_baseline_failures() -> None:
    result = _audit_result("legacy_claims_audit", "FAIL: app/app.py contains missing disclaimer\n")
    assert result == {
        "status": "FAIL",
        "failure_lines": ["FAIL: app/app.py contains missing disclaimer"],
    }


def test_loop_claims_audit_requires_success_marker() -> None:
    passing = _audit_result(
        "loop_claims_audit",
        "Lab Loop claim text, numeric sources, figure hashes, and REAL provenance verified\n",
    )
    failing = _audit_result("loop_claims_audit", "no result\n")
    assert passing["status"] == "PASS"
    assert failing["status"] == "FAIL"
