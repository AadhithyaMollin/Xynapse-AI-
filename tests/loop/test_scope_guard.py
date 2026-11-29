"""Enforce the Lab Loop file boundary against the recorded branch base."""
from __future__ import annotations

import fnmatch
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_FILE = ROOT / "docs" / "loop" / "BASE_SHA.txt"


def _git(*args: str) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    )
    return completed.stdout


def _allowed(path: str) -> bool:
    path = path.removeprefix("./").rstrip("/")
    prefixes = (
        "src/xynapse/loop/",
        "tests/loop/",
        "docs/loop/",
        "reports/loop/",
        "demo_data_loop/",
    )
    exact_paths = {
        "configs/loop.yaml",
        "configs/loop_v2.yaml",
        "scripts/run_loop_benchmark.py",
        "scripts/make_loop_report.py",
        "app/app.py",
        "README.md",
        "PROGRESS.md",
        "requirements.txt",
        "requirements.lock",
        "pytest.ini",
    }
    patterns = (
        "scripts/loop_*.py",
        "docs/model_cards/loop_*.md",
        "app/loop_*.py",
        "app/pages/*loop*.py",
    )
    prefix_directories = {prefix.rstrip("/") for prefix in prefixes}
    return (
        path in exact_paths
        or path in prefix_directories
        or path.startswith(prefixes)
        or any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)
    )


def _protected_worktree_path(path: str) -> bool:
    path = path.removeprefix("./").rstrip("/")
    protected_exact = {
        "configs/loop.yaml",
        "docs/loop/PREREG.md",
        "docs/loop/VERIFICATION.md",
        "reports/loop/aggregated.json",
        "reports/loop/frozen_loop_params.json",
        "reports/loop/mutation_check.json",
        "reports/loop/LOOP_REPORT.md",
    }
    if path in protected_exact or path.startswith("docs/loop/DATA_INVENTORY."):
        return True
    if path.startswith(("reports/loop/episodes/", "reports/loop/checkpoints/")):
        return True
    if path.startswith("src/xynapse/loop/"):
        return not path.startswith("src/xynapse/loop/v2/") and path not in {
            "src/xynapse/loop/cli.py",
            "src/xynapse/loop/state.py",
        }
    if path.startswith("tests/loop/"):
        return not path.startswith("tests/loop/v2/") and path != "tests/loop/test_scope_guard.py"
    return False


def _without_loop_block(text: str) -> str:
    begin = "<!-- LOOP:BEGIN -->"
    end = "<!-- LOOP:END -->"
    begin_count, end_count = text.count(begin), text.count(end)
    if begin_count == 0 and end_count == 0:
        return text
    if begin_count != 1 or end_count != 1 or text.index(begin) > text.index(end):
        raise AssertionError("README.md must contain exactly one ordered LOOP marker pair")
    start = text.index(begin)
    stop = text.index(end) + len(end)
    if stop < len(text) and text[stop] == "\n":
        stop += 1
    return text[:start] + text[stop:]


def test_v2_paths_are_allowlisted_without_unprotecting_v1_artifacts() -> None:
    allowed_v2 = (
        "src/xynapse/loop/v2/meta.py",
        "tests/loop/v2/test_meta.py",
        "configs/loop_v2.yaml",
        "scripts/loop_v2_diagnose.py",
        "docs/loop/v2/SPEC_V2.md",
        "docs/model_cards/loop_v2_meta_prior.md",
        "reports/loop/v2/diagnosis_v2.json",
        "app/pages/2_lab_loop.py",
    )
    for path in allowed_v2:
        assert _allowed(path), path

    protected_v1 = (
        "src/xynapse/loop/model.py",
        "configs/loop.yaml",
        "tests/loop/test_metrics.py",
        "docs/loop/PREREG.md",
        "docs/loop/VERIFICATION.md",
        "docs/loop/DATA_INVENTORY.json",
        "reports/loop/aggregated.json",
        "reports/loop/LOOP_REPORT.md",
        "reports/loop/episodes/example.json",
        "reports/loop/checkpoints/example.json",
    )
    for path in protected_v1:
        assert _protected_worktree_path(path), path

    allowed_exceptions = (
        "src/xynapse/loop/v2/meta.py",
        "src/xynapse/loop/cli.py",
        "src/xynapse/loop/state.py",
        "tests/loop/v2/test_meta.py",
        "tests/loop/test_scope_guard.py",
    )
    for path in allowed_exceptions:
        assert not _protected_worktree_path(path), path


def test_scope_guard_from_recorded_base() -> None:
    base = BASE_FILE.read_text(encoding="utf-8").strip()
    if not base:
        raise AssertionError(f"{BASE_FILE} is empty")
    _git("rev-parse", "--verify", f"{base}^{{commit}}")

    changed: set[str] = set()
    worktree_changed: set[str] = set()
    deleted: set[str] = set()
    for line in _git("diff", "--name-status", base, "HEAD").splitlines():
        fields = line.split("\t")
        status = fields[0]
        paths = fields[1:]
        changed.update(paths)
        if status.startswith("D"):
            deleted.update(paths)

    for line in _git("status", "--porcelain", "--untracked-files=all").splitlines():
        status = line[:2]
        path_field = line[3:]
        paths = path_field.split(" -> ") if " -> " in path_field else [path_field]
        changed.update(paths)
        worktree_changed.update(paths)
        if "D" in status:
            deleted.update(paths)

    protected = sorted(path for path in worktree_changed if _protected_worktree_path(path))
    disallowed = sorted(path for path in changed if not _allowed(path))
    assert not deleted, f"Scope guard forbids deletions: {sorted(deleted)}"
    assert not protected, f"Working-tree changes touch protected v1 paths: {protected}"
    assert not disallowed, f"Changed paths outside Lab Loop allowlist: {disallowed}"

    progress = _git("diff", "--numstat", base, "--", "PROGRESS.md").splitlines()
    deleted_progress = []
    for line in progress:
        added, removed, path = line.split("\t", 2)
        if removed != "0":
            deleted_progress.append((path, added, removed))
    assert not deleted_progress, f"PROGRESS.md must be append-only: {deleted_progress}"

    base_readme = _git("show", f"{base}:README.md")
    current_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert _without_loop_block(base_readme) == _without_loop_block(current_readme), (
        "README.md changed outside the LOOP:BEGIN/LOOP:END block"
    )
