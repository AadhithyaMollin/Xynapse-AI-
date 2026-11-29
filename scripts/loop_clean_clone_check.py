#!/usr/bin/env python3
"""Clone the current branch and verify its loop tests, real CLI, and app health."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
INVENTORY_RELATIVE = Path("docs/loop/DATA_INVENTORY.json")


class CleanCloneError(RuntimeError):
    """The fresh clone or one of its verification steps failed."""


def _run(command: list[str], *, cwd: Path, env: dict[str, str], timeout: int, step: str) -> str:
    try:
        result = subprocess.run(
            command, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise CleanCloneError(f"{step} exceeded {timeout}s") from exc
    output = result.stdout + result.stderr
    if result.returncode:
        raise CleanCloneError(f"{step} failed (exit {result.returncode}):\n{output[-6000:]}")
    print(output.rstrip())
    return output


def _real_results_row(root: Path, data_root: Path, inventory: dict[str, Any], destination: Path) -> bool:
    import pandas as pd

    source_root = str((root.resolve() / "src"))
    if not Path(source_root).is_dir():
        raise CleanCloneError(f"{root}: cloned source package directory is missing")
    sys.path.insert(0, source_root)
    try:
        from xynapse.loop.schema import parse_mutation
    finally:
        sys.path.remove(source_root)

    assay = next(
        (item for item in inventory.get("protein_gym_case_study_assays", [])
         if item.get("assay_id") == "PTEN_HUMAN_Matreyek_2021"),
        None,
    )
    if assay is None:
        print("Real CLI smoke skipped: PTEN assay inventory entry is absent.")
        return False
    recorded_archive = next(
        (Path(path) for path in inventory.get("source_files", {})
         if Path(path).name == "DMS_ProteinGym_substitutions.zip"),
        None,
    )
    if recorded_archive is None:
        print("Real CLI smoke skipped: verified ProteinGym archive path is absent from inventory.")
        return False
    try:
        relative_archive = recorded_archive.relative_to(Path(inventory["data_root"]))
    except ValueError as exc:
        raise CleanCloneError("DATA_INVENTORY.json archive path is not beneath its recorded data_root") from exc
    archive = data_root / relative_archive
    if not archive.is_file():
        print(f"Real CLI smoke skipped: supplied data root lacks recorded archive {archive}.")
        return False
    archive_digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if archive_digest != assay.get("source_archive_sha256"):
        raise CleanCloneError(f"{archive}: source archive checksum differs from DATA_INVENTORY.json")
    try:
        with zipfile.ZipFile(archive) as archive_zip:
            raw_member = archive_zip.read(assay["member"])
    except (OSError, KeyError, zipfile.BadZipFile) as exc:
        raise CleanCloneError(f"{archive}: cannot read recorded assay member {assay.get('member')!r}: {exc}") from exc
    labels = pd.read_csv(io.BytesIO(raw_member))
    required = {"mutant", "DMS_score"}
    if not required.issubset(labels.columns):
        raise CleanCloneError(f"{archive}!{assay['member']}: missing assay columns {sorted(required - set(labels.columns))}")

    prediction_path = data_root / "processed/predictions.parquet"
    if not prediction_path.is_file():
        print(f"Real CLI smoke skipped: no scored pool at {prediction_path}.")
        return False
    predictions = pd.read_parquet(prediction_path)
    required_keys = ("protein_id", "position", "wt", "mut")
    missing = [column for column in required_keys if column not in predictions.columns]
    if missing:
        raise CleanCloneError(f"{prediction_path}: missing mutation columns {missing}")
    candidates = {
        (str(row.protein_id), int(row.position), str(row.wt), str(row.mut))
        for row in predictions.loc[predictions["protein_id"].eq("P60484"), list(required_keys)].itertuples(index=False)
    }
    matched: list[tuple[str, float, int, str, str]] = []
    for token, raw_value in zip(labels["mutant"], labels["DMS_score"], strict=True):
        try:
            key = parse_mutation(str(token), protein_id="P60484")
        except ValueError:
            continue
        if (key.protein_id, key.position, key.wt, key.mut) not in candidates or pd.isna(raw_value):
            continue
        value = float(raw_value)
        if not math.isfinite(value):
            continue
        matched.append((str(token), value, key.position, key.wt, key.mut))
    if not matched:
        raise CleanCloneError(f"{archive}!{assay['member']}: no finite real assay observation intersects the verified PTEN pool")
    mutation, value, position, wt, mutant = matched[0]
    pd.DataFrame([{
        "protein_id": "P60484", "position": position, "wt": wt, "mut": mutant,
        "value": value, "assay_id": assay["assay_id"],
    }]).to_csv(destination, index=False)
    print(f"Prepared one checksum-verified real observation {mutation} from {assay['assay_id']} for CLI smoke.")
    return True


def _cli_smoke(clone: Path, python: Path, data_root: Path, results_path: Path) -> None:
    inventory = clone / INVENTORY_RELATIVE
    pool = data_root / "processed/predictions.parquet"
    state = clone / "clean_clone_session.json"
    batch_before = clone / "clean_clone_batch_before.csv"
    batch_after = clone / "clean_clone_batch_after.csv"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(clone / "src")
    environment["XYNAPSE_DATA_ROOT"] = str(data_root)
    init = [
        str(python), "-m", "xynapse.loop", "init", "--pool", str(pool),
        "--provenance", str(inventory), "--protein", "P60484", "--target", "stability",
        "--objective", "maximize", "--state", str(state),
    ]
    _run(init, cwd=clone, env=environment, timeout=180, step="clean-clone real CLI init")
    _run(
        [str(python), "-m", "xynapse.loop", "propose", "--state", str(state), "--k", "2", "--out", str(batch_before)],
        cwd=clone, env=environment, timeout=180, step="clean-clone real CLI first propose",
    )
    _run(
        [str(python), "-m", "xynapse.loop", "ingest", "--state", str(state), "--results", str(results_path)],
        cwd=clone, env=environment, timeout=180, step="clean-clone real CLI ingest",
    )
    _run(
        [str(python), "-m", "xynapse.loop", "propose", "--state", str(state), "--k", "2", "--out", str(batch_after)],
        cwd=clone, env=environment, timeout=180, step="clean-clone real CLI resumed propose",
    )
    if not state.is_file() or not batch_before.is_file() or not batch_after.is_file():
        raise CleanCloneError("clean-clone CLI did not create the state and both proposal CSVs")


def _app_health(clone: Path, python: Path, data_root: Path | None, log_path: Path) -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = int(listener.getsockname()[1])
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(clone / "src")
    if data_root is not None:
        environment["XYNAPSE_DATA_ROOT"] = str(data_root)
    command = [
        str(python), "-m", "streamlit", "run", str(clone / "app/app.py"),
        "--server.headless", "true", "--server.port", str(port),
    ]
    with log_path.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=clone, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 60.0
        healthy = False
        try:
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=2.0) as response:
                        healthy = response.status == 200 and response.read().decode("utf-8").strip() == "ok"
                    if healthy:
                        break
                except (urllib.error.URLError, TimeoutError, OSError):
                    time.sleep(0.5)
            if not healthy:
                raise CleanCloneError(f"clean-clone Streamlit health check failed; inspect {log_path}")
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
    print("Clean-clone Streamlit headless health check returned ok.")


def run(root: Path, data_root: Path | None, *, install: bool = True) -> None:
    root = root.resolve()
    branch = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    if not branch or branch == "HEAD":
        raise CleanCloneError("clean-clone verification requires a named checked-out branch")
    if data_root is not None:
        data_root = data_root.expanduser().resolve()
        if not data_root.is_dir():
            raise CleanCloneError(f"{data_root}: supplied XYNAPSE_DATA_ROOT does not exist")

    with tempfile.TemporaryDirectory(prefix="xynapse-lab-loop-clean-clone-") as temporary:
        temporary_root = Path(temporary)
        clone = temporary_root / "repo"
        _run(
            ["git", "clone", "--no-hardlinks", "--branch", branch, str(root), str(clone)],
            cwd=root, env=os.environ.copy(), timeout=180, step="clean-clone git clone",
        )
        venv = temporary_root / "venv"
        _run([sys.executable, "-m", "venv", str(venv)], cwd=clone, env=os.environ.copy(), timeout=120, step="fresh venv creation")
        python = venv / "bin/python"
        if install:
            _run(
                [str(python), "-m", "pip", "install", "--disable-pip-version-check", "-r", str(clone / "requirements.txt")],
                cwd=clone, env=os.environ.copy(), timeout=1800, step="clean-clone requirements install",
            )
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = "0"
        environment["PYTHONPATH"] = str(clone / "src")
        _run(
            [str(python), "-m", "pytest", "tests/loop", "-q"],
            cwd=clone, env=environment, timeout=1800, step="clean-clone loop test suite",
        )

        result_csv = temporary_root / "one-real-pten-observation.csv"
        cli_data_verified = False
        if data_root is not None:
            inventory = json.loads((clone / INVENTORY_RELATIVE).read_text(encoding="utf-8"))
            if Path(inventory.get("data_root", "")).resolve() != data_root:
                print("Inventory data_root differs from supplied root; pool paths will still be verified by checksum.")
            cli_data_verified = _real_results_row(clone, data_root, inventory, result_csv)
        if cli_data_verified:
            _cli_smoke(clone, python, data_root, result_csv)
        else:
            print("Clean-clone CLI real-data smoke not run; no verified real PTEN pool and assay were available.")
        _app_health(clone, python, data_root, temporary_root / "streamlit.log")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="local repository whose checked-out branch is cloned")
    parser.add_argument("--data-root", type=Path, default=None, help="optional XYNAPSE_DATA_ROOT for real-data checks")
    parser.add_argument("--skip-install", action="store_true", help="reuse only for a local diagnostic; final verification must install requirements")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        run(args.root, args.data_root, install=not args.skip_install)
    except (CleanCloneError, OSError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print("Clean-clone verification completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
