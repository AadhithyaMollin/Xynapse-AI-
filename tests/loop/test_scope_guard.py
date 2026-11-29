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


def test_scope_guard_from_recorded_base() -> None:
    base = BASE_FILE.read_text(encoding="utf-8").strip()
    if not base:
        raise AssertionError(f"{BASE_FILE} is empty")
    _git("rev-parse", "--verify", f"{base}^{{commit}}")

    changed: set[str] = set()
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
        if "D" in status:
            deleted.update(paths)

    disallowed = sorted(path for path in changed if not _allowed(path))
    assert not deleted, f"Scope guard forbids deletions: {sorted(deleted)}"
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
