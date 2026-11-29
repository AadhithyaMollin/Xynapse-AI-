from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from xynapse.loop.columns import MUTATION_KEY_COLUMNS, TIER1_FEATURE_COLUMNS
from xynapse.loop.io import CandidateLoadError, load_candidates
from xynapse.loop.schema import CANONICAL_AA
from xynapse.loop.state import (
    LoopStateError,
    export_state,
    ingest_state,
    initialize_state,
    propose_state,
    session_diagnostics,
    session_status,
)

ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_pool(directory: Path, *, anchor_offset: float = 0.0) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for position, wt in enumerate(("A", "C", "D", "E"), start=1):
        for mut in CANONICAL_AA:
            if mut != wt:
                rows.append(("PTEST", position, wt, mut))
    predictions = pd.DataFrame(rows, columns=MUTATION_KEY_COLUMNS)
    predictions["ddg_pred"] = np.arange(len(rows), dtype=float) / 13.0 + anchor_offset
    predictions["p_impact"] = np.linspace(0.01, 0.99, len(rows))
    features = pd.DataFrame(rows, columns=MUTATION_KEY_COLUMNS)
    for column_index, column in enumerate(TIER1_FEATURE_COLUMNS):
        if column not in MUTATION_KEY_COLUMNS:
            features[column] = np.arange(len(rows), dtype=float) * (column_index + 1) / 17.0
    predictions["esm_llr"] = features["esm_llr"]
    prediction_path = directory / "predictions.parquet"
    feature_path = directory / "features_tier1.parquet"
    predictions.to_parquet(prediction_path, index=False)
    features.to_parquet(feature_path, index=False)
    manifest = ROOT / "reports" / "model_artifact_bundle.json"
    provenance = {
        "predictions_sha256": _sha256(prediction_path),
        "features_sha256": _sha256(feature_path),
        "model_artifact_manifest_sha256": _sha256(manifest),
    }
    (directory / "pipeline_summary.json").write_text(json.dumps(provenance), encoding="utf-8")
    return directory


def _result_csv(pool_path: Path, output: Path, *, bad_wt: bool = False) -> Path:
    pool = load_candidates(pool_path, "PTEST", "stability")
    selected = pool.iloc[[0, 1]].loc[:, list(MUTATION_KEY_COLUMNS)].copy()
    selected["value"] = [0.25, 0.75]
    if bad_wt:
        selected.loc[0, "wt"] = "W"
    selected.to_csv(output, index=False)
    return output


def _cli_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONHASHSEED"] = "0"
    return env


def _run_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "xynapse.loop", *arguments],
        cwd=ROOT, env=_cli_env(), text=True, capture_output=True, check=False,
    )


def test_cli_and_api_propose_identical_batch(tmp_path: Path) -> None:
    pool_path = _make_pool(tmp_path / "pool")
    api_state = tmp_path / "api-state.json"
    cli_state = tmp_path / "cli-state.json"
    initialize_state(
        pool_path=pool_path, protein_id="PTEST", target="stability", objective="maximize", state_path=api_state
    )
    process = _run_cli(
        "init", "--pool", str(pool_path), "--protein", "PTEST", "--target", "stability",
        "--objective", "maximize", "--state", str(cli_state),
    )
    assert process.returncode == 0, process.stderr
    api_csv = tmp_path / "api.csv"
    cli_csv = tmp_path / "cli.csv"
    api_batch = propose_state(api_state, k=6, output_path=api_csv)
    process = _run_cli("propose", "--state", str(cli_state), "--k", "6", "--out", str(cli_csv))
    assert process.returncode == 0, process.stderr
    pd.testing.assert_frame_equal(api_batch, pd.read_csv(cli_csv), check_dtype=False, check_exact=False, atol=1e-12)
    assert api_csv.read_bytes() == cli_csv.read_bytes()
    assert set(api_batch["data_origin"]) == {"REAL"}
    assert json.loads(api_batch.iloc[0]["dataset_ids"]) == ["PTEST:stability"]
    assert json.loads(api_batch.iloc[0]["dataset_checksums"])


def test_cli_init_propose_ingest_propose_matches_api_round_trip(tmp_path: Path) -> None:
    pool_path = _make_pool(tmp_path / "pool")
    cli_state = tmp_path / "cli-state.json"
    api_state = tmp_path / "api-state.json"
    init_args = (
        "--pool", str(pool_path), "--protein", "PTEST", "--target", "stability",
        "--objective", "maximize", "--state",
    )
    process = _run_cli("init", *init_args, str(cli_state))
    assert process.returncode == 0, process.stderr
    initialize_state(
        pool_path=pool_path, protein_id="PTEST", target="stability", objective="maximize", state_path=api_state
    )

    cli_first_path, api_first_path = tmp_path / "cli-first.csv", tmp_path / "api-first.csv"
    process = _run_cli("propose", "--state", str(cli_state), "--k", "4", "--out", str(cli_first_path))
    assert process.returncode == 0, process.stderr
    api_first = propose_state(api_state, k=4, output_path=api_first_path)
    pd.testing.assert_frame_equal(api_first, pd.read_csv(cli_first_path), check_dtype=False, check_exact=False, atol=1e-12)

    result_path = tmp_path / "measured.csv"
    measurements = pd.DataFrame([
        {"protein_id": row.protein_id, "position": row.position, "wt": row.wt, "mut": row.mut,
         "value": float(row.position) + index / 10.0}
        for index, row in enumerate(api_first.itertuples(index=False))
    ])
    measurements.to_csv(result_path, index=False)
    process = _run_cli("ingest", "--state", str(cli_state), "--results", str(result_path))
    assert process.returncode == 0, process.stderr
    ingested, report = ingest_state(api_state, result_path)
    assert ingested == len(measurements) and report.empty

    cli_second_path, api_second_path = tmp_path / "cli-second.csv", tmp_path / "api-second.csv"
    process = _run_cli("propose", "--state", str(cli_state), "--k", "5", "--out", str(cli_second_path))
    assert process.returncode == 0, process.stderr
    api_second = propose_state(api_state, k=5, output_path=api_second_path)
    pd.testing.assert_frame_equal(api_second, pd.read_csv(cli_second_path), check_dtype=False, check_exact=False, atol=1e-12)
    assert api_second_path.read_bytes() == cli_second_path.read_bytes()


def test_state_round_trip_resume_matches_uninterrupted_proposals(tmp_path: Path) -> None:
    pool_path = _make_pool(tmp_path / "pool")
    state_a = tmp_path / "resumed.json"
    state_b = tmp_path / "uninterrupted.json"
    initialize_state(
        pool_path=pool_path, protein_id="PTEST", target="stability", objective="maximize", state_path=state_a
    )
    initialize_state(
        pool_path=pool_path, protein_id="PTEST", target="stability", objective="maximize", state_path=state_b
    )
    first_a = propose_state(state_a, k=4)
    first_b = propose_state(state_b, k=4)
    pd.testing.assert_frame_equal(first_a, first_b)
    results = tmp_path / "results.csv"
    pd.DataFrame([
        {"protein_id": row.protein_id, "position": row.position, "wt": row.wt, "mut": row.mut,
         "value": float(row.position) + index / 10.0}
        for index, row in enumerate(first_a.itertuples(index=False))
    ]).to_csv(results, index=False)
    ingest_state(state_a, results)
    ingest_state(state_b, results)
    # Reloading state after the second proposal is equivalent to process restart/resume.
    second_a = propose_state(state_a, k=5)
    second_b = propose_state(state_b, k=5)
    pd.testing.assert_frame_equal(second_a, second_b)
    state = json.loads(state_a.read_text(encoding="utf-8"))
    assert state["round_counter"] == 2
    assert len(state["round_seeds"]) == 2
    assert state["self_checksum"]


def test_tampered_state_and_changed_pool_are_rejected(tmp_path: Path) -> None:
    pool_path = _make_pool(tmp_path / "pool")
    state_path = tmp_path / "state.json"
    initialize_state(
        pool_path=pool_path, protein_id="PTEST", target="stability", objective="maximize", state_path=state_path
    )
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    payload["objective"] = "minimize"
    state_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(LoopStateError, match="self-checksum mismatch"):
        session_status(state_path)

    changed_pool = _make_pool(tmp_path / "changed-pool", anchor_offset=0.125)
    clean_state = tmp_path / "clean-state.json"
    initialize_state(
        pool_path=pool_path, protein_id="PTEST", target="stability", objective="maximize", state_path=clean_state
    )
    payload = json.loads(clean_state.read_text(encoding="utf-8"))
    payload["pool_path"] = str(changed_pool.resolve())
    unsigned = {key: value for key, value in payload.items() if key != "self_checksum"}
    payload["self_checksum"] = hashlib.sha256(
        json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()
    clean_state.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(LoopStateError, match="pool fingerprint mismatch"):
        session_status(clean_state)


def test_ingest_bad_wild_type_refuses_and_allow_partial_reports(tmp_path: Path) -> None:
    pool_path = _make_pool(tmp_path / "pool")
    state_path = tmp_path / "state.json"
    initialize_state(
        pool_path=pool_path, protein_id="PTEST", target="stability", objective="maximize", state_path=state_path
    )
    results = _result_csv(pool_path, tmp_path / "bad-results.csv", bad_wt=True)
    before = state_path.read_bytes()
    count, report = ingest_state(state_path, results)
    assert count == 0
    assert report.loc[0, "reason"] == "wild_type_mismatch"
    assert state_path.read_bytes() == before
    count, report = ingest_state(state_path, results, allow_partial=True)
    assert count == 1
    assert report.loc[0, "reason"] == "wild_type_mismatch"
    assert session_status(state_path)["n_labeled"] == 1


def test_filtered_real_pool_state_and_diagnostics_stay_bound_to_verified_candidates(tmp_path: Path) -> None:
    pool_path = _make_pool(tmp_path / "pool")
    pool = load_candidates(pool_path, "PTEST", "stability")
    selected = pool.iloc[:32]
    selected_keys = list(selected.loc[:, list(MUTATION_KEY_COLUMNS)].itertuples(index=False, name=None))
    state_path = tmp_path / "filtered-state.json"
    initialize_state(
        pool_path=pool_path, protein_id="PTEST", target="stability", objective="maximize",
        state_path=state_path, candidate_keys=selected_keys,
    )
    assert session_status(state_path)["pool_size"] == len(selected_keys)
    batch = propose_state(state_path, k=2)
    result = pd.DataFrame([
        {"protein_id": row.protein_id, "position": row.position, "wt": row.wt, "mut": row.mut, "value": 0.5}
        for row in batch.itertuples(index=False)
    ])
    results_path = tmp_path / "filtered-results.csv"
    result.to_csv(results_path, index=False)
    ingest_state(state_path, results_path)
    diagnostics = session_diagnostics(state_path)
    assert len(diagnostics["labeled_predictions"]) == 2
    assert len(diagnostics["pool_epistemic_std"]) == len(selected_keys)


def test_state_rebases_pool_under_xynapse_data_root_after_relocation(tmp_path: Path, monkeypatch) -> None:
    old_pool = _make_pool(tmp_path / "old-data" / "processed" / "lab_loop_pools" / "PTEST")
    state_path = tmp_path / "portable-state.json"
    initialize_state(
        pool_path=old_pool, protein_id="PTEST", target="stability", objective="maximize", state_path=state_path
    )
    new_data = tmp_path / "new-data"
    new_pool = new_data / "processed" / "lab_loop_pools" / "PTEST"
    shutil.copytree(old_pool, new_pool)
    shutil.rmtree(tmp_path / "old-data")
    monkeypatch.setenv("XYNAPSE_DATA_ROOT", str(new_data))
    before_read = state_path.read_bytes()
    assert session_status(state_path)["pool_size"] == 4 * 19
    assert state_path.read_bytes() == before_read

    propose_state(state_path, k=1)
    rebased = json.loads(state_path.read_text(encoding="utf-8"))
    assert rebased["pool_path"] == str(new_pool.resolve())
    assert rebased["self_checksum"]


def test_state_export_preserves_a_verified_copy(tmp_path: Path) -> None:
    pool_path = _make_pool(tmp_path / "pool")
    state_path = tmp_path / "state.json"
    initialize_state(
        pool_path=pool_path, protein_id="PTEST", target="stability", objective="maximize", state_path=state_path
    )
    exported = export_state(state_path, tmp_path / "exported.json")
    assert exported.read_bytes() == state_path.read_bytes()
