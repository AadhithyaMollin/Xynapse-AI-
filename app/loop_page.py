"""Real-data Lab Loop page with retrospective measured-data workflows."""
from __future__ import annotations

from io import BytesIO
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

if __package__ or (
    "app" in sys.modules and getattr(sys.modules["app"], "__path__", None) is not None
):
    from app.app import (
        ProteinDataLoadError,
        _mutation_heatmap_figure,
        _render_structure,
        discover_protein_registry,
        load_alpha_fold_pdb,
    )
else:
    from app import (
        ProteinDataLoadError,
        _mutation_heatmap_figure,
        _render_structure,
        discover_protein_registry,
        load_alpha_fold_pdb,
    )
from xynapse.loop.acquire import propose_strategy
from xynapse.loop.columns import ANCHOR_COLUMN_BY_TARGET, MUTATION_KEY_COLUMNS
from xynapse.loop.config import load_config
from xynapse.loop.io import CandidateLoadError, load_candidates, load_observations
from xynapse.loop.metrics import enrichment_factor_vectorized, top_q_keys
from xynapse.loop.schema import MutationKey, parse_mutation
from xynapse.loop.state import (
    LoopStateError,
    export_state,
    ingest_state,
    initialize_state,
    propose_state,
    session_diagnostics,
    session_status,
)

LOGGER = logging.getLogger(__name__)
DISCLAIMER = "Predictions are computational hypotheses, not experimental findings."
MAVEDB_SCORE_ACCESSIONS = frozenset({"Q9H3D4", "O15350"})
THREE_TO_ONE = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}
MAVEDB_HGVS_PRO = re.compile(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})")


class LabLoopPageError(ValueError):
    """The page cannot load or verify the selected real-data inputs."""


@st.cache_data(show_spinner=False)
def _read_accession_predictions(
    path: str, accession: str, modified_ns: int, size_bytes: int
) -> pd.DataFrame:
    del modified_ns, size_bytes
    predictions = pd.read_parquet(path)
    if "protein_id" not in predictions:
        raise LabLoopPageError(f"{path}: prediction table has no protein_id column")
    return predictions.loc[predictions["protein_id"].astype(str).eq(accession)].copy()


def _missing_pipeline_assets(project_root: Path) -> list[str]:
    model_dir = project_root / "models/esm2_t12_35M"
    try:
        _prepare_pipeline_assets(project_root, model_dir)
    except LabLoopPageError as exc:
        return [str(exc)]
    return []


def _prepare_pipeline_assets(project_root: Path, model_dir: Path) -> None:
    frozen_path = model_dir / "FROZEN.json"
    bundle_manifest_path = project_root / "reports/model_artifact_bundle.json"
    try:
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise LabLoopPageError(f"frozen model inventory is missing or unreadable: {frozen_path}")
    try:
        bundle_manifest = json.loads(bundle_manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise LabLoopPageError(f"model bundle manifest is missing or unreadable: {bundle_manifest_path}") from exc

    archive_name = bundle_manifest.get("archive")
    if not isinstance(archive_name, str) or Path(archive_name).name != archive_name:
        raise LabLoopPageError(f"invalid model archive path in {bundle_manifest_path}")
    archive_path = project_root / "models/esm2_t12_35M_handoff" / archive_name
    if not archive_path.is_file():
        raise LabLoopPageError(f"model bundle archive is missing: {archive_path}")
    expected_archive_hash = bundle_manifest.get("archive_sha256")
    if _sha256_file(archive_path) != expected_archive_hash:
        raise LabLoopPageError(f"model bundle archive checksum mismatch: {archive_path}")

    frozen_files = frozen.get("model_files_sha256")
    if not isinstance(frozen_files, dict) or not frozen_files:
        raise LabLoopPageError(f"frozen model inventory has no model file hashes: {frozen_path}")
    try:
        with zipfile.ZipFile(archive_path) as archive:
            for relative, expected_hash in frozen_files.items():
                relative_path = Path(str(relative))
                if relative_path.is_absolute() or ".." in relative_path.parts:
                    raise LabLoopPageError(f"unsafe model path in frozen inventory: {relative}")
                target = model_dir / relative_path
                if target.is_file():
                    if _sha256_file(target) != expected_hash:
                        raise LabLoopPageError(f"frozen model file checksum mismatch: {target}")
                    continue
                member = f"esm2_t12_35M/{relative_path.as_posix()}"
                try:
                    payload = archive.read(member)
                except KeyError as exc:
                    raise LabLoopPageError(f"model bundle is missing required file {member}") from exc
                observed_hash = hashlib.sha256(payload).hexdigest()
                if observed_hash != expected_hash:
                    raise LabLoopPageError(f"model bundle file checksum mismatch: {member}")
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary_path: Path | None = None
                try:
                    with tempfile.NamedTemporaryFile(
                        prefix=f"{target.name}-", dir=target.parent, delete=False
                    ) as stream:
                        temporary_path = Path(stream.name)
                        stream.write(payload)
                    os.replace(temporary_path, target)
                    temporary_path = None
                finally:
                    if temporary_path is not None:
                        temporary_path.unlink(missing_ok=True)
    except (OSError, zipfile.BadZipFile) as exc:
        raise LabLoopPageError(f"could not read frozen model bundle {archive_path}: {exc}") from exc

    source_features = project_root / "processed/features_tier1.parquet"
    target_features = project_root / "data/processed/features_tier1.parquet"
    if not target_features.is_file():
        if not source_features.is_file():
            raise LabLoopPageError(f"pipeline reference features are missing: {source_features}")
        target_features.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_features, target_features)
def _load_accession_predictions(
    project_root: Path, accession: str
) -> tuple[pd.DataFrame, Path, bool]:
    generated_release = (
        project_root / "releases/generated_accessions" / accession / "predictions.parquet"
    )
    standard_candidates = (
        project_root / "data/processed/predictions.parquet",
        project_root / "processed/predictions.parquet",
        project_root / "demo_data/predictions.parquet",
    )
    candidates = (
        ((generated_release,) + standard_candidates)
        if accession in MAVEDB_SCORE_ACCESSIONS
        else standard_candidates + (generated_release,)
    )
    for path in candidates:
        if not path.is_file():
            continue
        stat = path.stat()
        frame = _read_accession_predictions(str(path), accession, stat.st_mtime_ns, stat.st_size)
        if not frame.empty:
            return frame, path, "demo_data" in path.parts

    output_dir = project_root / "processed/lab_loop_accessions" / accession
    output_path = output_dir / "predictions.parquet"
    if output_path.is_file():
        stat = output_path.stat()
        frame = _read_accession_predictions(str(output_path), accession, stat.st_mtime_ns, stat.st_size)
        if not frame.empty:
            return frame, output_path, False

    missing = _missing_pipeline_assets(project_root)
    if missing:
        raise LabLoopPageError(
            f"Cannot run predictions for {accession}; missing " + "; ".join(missing)
        )

    env = os.environ.copy()
    src_path = str(project_root / "src")
    env["PYTHONPATH"] = os.pathsep.join(
        value for value in (src_path, env.get("PYTHONPATH", "")) if value
    )
    command = [
        sys.executable, "-m", "xynapse.pipeline", "--uniprot", accession,
        "--esm-model", "dev", "--out", str(output_dir),
    ]
    try:
        with st.spinner(f"Running the prediction pipeline for {accession}..."):
            result = subprocess.run(
                command, cwd=project_root, env=env, capture_output=True, text=True, check=False,
            )
    except OSError as exc:
        raise LabLoopPageError(f"Could not start the prediction pipeline: {exc}") from exc
    if result.returncode:
        detail = (result.stderr or result.stdout).strip().splitlines()
        message = detail[-1] if detail else f"process exited with code {result.returncode}"
        raise LabLoopPageError(f"Prediction pipeline failed for {accession}: {message}")
    if not output_path.is_file():
        raise LabLoopPageError(f"Prediction pipeline completed without creating {output_path}")
    stat = output_path.stat()
    frame = _read_accession_predictions(str(output_path), accession, stat.st_mtime_ns, stat.st_size)
    if frame.empty:
        raise LabLoopPageError(f"Prediction pipeline output contains no rows for {accession}")
    return frame, output_path, False


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise LabLoopPageError(f"{path}: could not read verified data file: {exc}") from exc
    return digest.hexdigest()


def _inventory(project_root: Path) -> dict[str, Any]:
    path = project_root / "docs/loop/DATA_INVENTORY.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LabLoopPageError(f"{path}: could not read the committed real-data inventory: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("data_origin") != "REAL":
        raise LabLoopPageError(f"{path}: a verified REAL data inventory is required")
    return payload


def _data_root(project_root: Path, inventory: dict[str, Any]) -> Path:
    configured = os.environ.get("XYNAPSE_DATA_ROOT")
    raw = configured if configured else inventory.get("data_root")
    if not isinstance(raw, str) or not raw.strip():
        raise LabLoopPageError("set XYNAPSE_DATA_ROOT to the real processed-data directory")
    root = Path(raw).expanduser().resolve()
    if not root.is_dir():
        bundled_data = project_root / "processed"
        if not configured and all(
            (bundled_data / filename).is_file()
            for filename in ("predictions.parquet", "features_tier1.parquet")
        ):
            return project_root.resolve()
        raise LabLoopPageError(
            f"{root}: real data root does not exist; set XYNAPSE_DATA_ROOT to the verified data folder"
        )
    return root


def _ensure_case_study_archive(
    archive_path: Path, inventory: dict[str, Any], assay: dict[str, Any]
) -> None:
    if archive_path.is_file():
        return
    expected_hash = assay.get("source_archive_sha256")
    expected_url = assay.get("source_url")
    source_files = inventory.get("source_files", {})
    records = [
        record for record in source_files.values()
        if isinstance(record, dict)
        and record.get("sha256") == expected_hash
        and record.get("source_url") == expected_url
    ] if isinstance(source_files, dict) else []
    if len(records) != 1:
        raise LabLoopPageError(
            f"inventory assay {assay.get('assay_id')!r}: no unique verified archive source is recorded"
        )
    parsed_url = urllib.parse.urlparse(str(expected_url))
    if parsed_url.scheme != "https" or parsed_url.hostname != "marks.hms.harvard.edu":
        raise LabLoopPageError(
            f"inventory assay {assay.get('assay_id')!r}: archive URL is not an approved HTTPS source"
        )
    expected_size = records[0].get("bytes")
    if not isinstance(expected_size, int) or expected_size <= 0:
        raise LabLoopPageError(
            f"inventory assay {assay.get('assay_id')!r}: archive byte size is missing or invalid"
        )

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    digest = hashlib.sha256()
    downloaded = 0
    request = urllib.request.Request(
        str(expected_url), headers={"User-Agent": "Xynapse-AI/1.0"}
    )
    try:
        with tempfile.NamedTemporaryFile(
            prefix="proteingym-", suffix=".zip", dir=archive_path.parent, delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            with urllib.request.urlopen(request, timeout=120) as response:
                final_url = urllib.parse.urlparse(response.geturl())
                if final_url.scheme != "https" or final_url.hostname != "marks.hms.harvard.edu":
                    raise LabLoopPageError("ProteinGym archive download redirected outside its verified HTTPS host")
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    if downloaded > expected_size:
                        raise LabLoopPageError(
                            f"ProteinGym archive exceeded its inventoried size of {expected_size} bytes"
                        )
                    digest.update(chunk)
                    stream.write(chunk)
        if downloaded != expected_size:
            raise LabLoopPageError(
                f"ProteinGym archive size mismatch; expected {expected_size} bytes, observed {downloaded}"
            )
        observed_hash = digest.hexdigest()
        if observed_hash != expected_hash:
            raise LabLoopPageError(
                f"ProteinGym archive checksum mismatch; expected {expected_hash}, observed {observed_hash}"
            )
        os.replace(temporary_path, archive_path)
        temporary_path = None
    except LabLoopPageError:
        raise
    except (OSError, urllib.error.URLError, TimeoutError) as exc:
        raise LabLoopPageError(f"could not download the verified ProteinGym archive: {exc}") from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _load_verified_pool(project_root: Path, data_root: Path, protein_id: str, target: str) -> pd.DataFrame:
    inventory_path = project_root / "docs/loop/DATA_INVENTORY.json"
    try:
        return load_candidates(
            data_root / "processed", protein_id, target, provenance_path=inventory_path
        )
    except CandidateLoadError as exc:
        raise LabLoopPageError(f"could not load the provenance-verified {protein_id} {target} pool: {exc}") from exc


def _case_study_assays(inventory: dict[str, Any], protein_id: str, target: str) -> list[dict[str, Any]]:
    return sorted(
        [
            assay for assay in inventory.get("protein_gym_case_study_assays", [])
            if assay.get("protein_id") == protein_id and assay.get("target") == target
        ],
        key=lambda assay: str(assay.get("assay_id", "")),
    )


def _load_case_study_labels(
    data_root: Path,
    inventory: dict[str, Any],
    assay: dict[str, Any],
    pool: pd.DataFrame,
) -> tuple[dict[tuple[str, int, str, str], float], dict[str, Any]]:
    archive_path = data_root / "raw/proteingym/DMS_ProteinGym_substitutions.zip"
    expected_archive_hash = assay.get("source_archive_sha256")
    if not isinstance(expected_archive_hash, str) or not expected_archive_hash:
        raise LabLoopPageError(f"inventory assay {assay.get('assay_id')!r}: missing source_archive_sha256")
    _ensure_case_study_archive(archive_path, inventory, assay)
    observed_archive_hash = _sha256_file(archive_path)
    if observed_archive_hash != expected_archive_hash:
        raise LabLoopPageError(
            f"{archive_path}: ProteinGym archive checksum mismatch; expected {expected_archive_hash}, "
            f"observed {observed_archive_hash}"
        )
    member = assay.get("member")
    if not isinstance(member, str) or not member:
        raise LabLoopPageError(f"inventory assay {assay.get('assay_id')!r}: missing archive member")
    try:
        with zipfile.ZipFile(archive_path) as archive:
            member_bytes = archive.read(member)
    except (OSError, KeyError, zipfile.BadZipFile) as exc:
        raise LabLoopPageError(f"{archive_path}: could not read assay member {member!r}: {exc}") from exc
    expected_member_hash = assay.get("sha256")
    observed_member_hash = _sha256_bytes(member_bytes)
    if observed_member_hash != expected_member_hash:
        raise LabLoopPageError(
            f"{archive_path}:{member}: assay checksum mismatch; expected {expected_member_hash}, "
            f"observed {observed_member_hash}"
        )
    try:
        labels_frame = pd.read_csv(BytesIO(member_bytes))
    except (UnicodeError, pd.errors.ParserError, ValueError) as exc:
        raise LabLoopPageError(f"{archive_path}:{member}: could not parse assay CSV: {exc}") from exc
    mutation_column = assay.get("mutant_column_in_archive")
    value_column = "DMS_score"
    missing = [column for column in (mutation_column, value_column) if column not in labels_frame.columns]
    if missing:
        raise LabLoopPageError(f"{archive_path}:{member}: missing assay columns {missing}")
    records = []
    for row_number, row in enumerate(labels_frame[[mutation_column, value_column]].itertuples(index=False, name=None), start=2):
        try:
            key = parse_mutation(str(row[0]), protein_id=str(assay["protein_id"]))
            value = float(row[1])
        except (TypeError, ValueError, OverflowError) as exc:
            raise LabLoopPageError(f"{archive_path}:{member}: row {row_number} has an invalid mutation or assay value: {exc}") from exc
        records.append({
            "protein_id": key.protein_id, "position": key.position, "wt": key.wt,
            "mut": key.mut, "value": value, "assay_id": assay["assay_id"],
        })
    valid, errors = load_observations(pd.DataFrame(records), pool)
    invalid = errors.loc[errors["severity"].eq("error")] if not errors.empty else errors
    if not invalid.empty:
        first = invalid.iloc[0].to_dict()
        raise LabLoopPageError(
            f"{archive_path}:{member}: {len(invalid)} assay row(s) failed candidate-pool validation; first={first}"
        )
    label_map = {
        (str(row.protein_id), int(row.position), str(row.wt), str(row.mut)): float(row.value)
        for row in valid.itertuples(index=False)
    }
    if not label_map:
        raise LabLoopPageError(f"{archive_path}:{member}: no valid assay labels intersect the verified scored pool")
    processed = inventory["processed_files"]
    checksums = {
        f"{assay['protein_id']}:predictions.parquet": processed["predictions.parquet"]["sha256"],
        f"{assay['protein_id']}:features_tier1.parquet": processed["features_tier1.parquet"]["sha256"],
        f"{assay['protein_id']}:model_artifact_bundle.json": inventory["model_bundle"]["manifest_sha256"],
        f"{assay['assay_id']}:DMS_ProteinGym_substitutions.zip": observed_archive_hash,
        f"{assay['protein_id']}:{member}": expected_member_hash,
    }
    return label_map, {
        "data_origin": "REAL",
        "assay_id": assay["assay_id"],
        "protein_id": assay["protein_id"],
        "label_rows_in_intersection": len(label_map),
        "scored_pool_rows": len(pool),
        "coverage_fraction_of_scored_pool": len(label_map) / len(pool),
        "dataset_ids": [assay["assay_id"], assay["protein_id"]],
        "dataset_checksums": checksums,
        "archive_sha256": observed_archive_hash,
    }


def _temporary_path(suffix: str) -> Path:
    with tempfile.NamedTemporaryFile(prefix="xynapse-lab-loop-", suffix=suffix, delete=False) as stream:
        return Path(stream.name)


def _new_session(
    *,
    pool_path: Path,
    inventory_path: Path,
    protein_id: str,
    target: str,
    objective: str,
    candidate_keys: list[tuple[str, int, str, str]] | None = None,
) -> Path:
    state_path = _temporary_path(".json")
    initialize_state(
        pool_path=pool_path,
        provenance_path=inventory_path,
        protein_id=protein_id,
        target=target,
        objective=objective,
        state_path=state_path,
        candidate_keys=candidate_keys,
    )
    return state_path


def _render_benchmark_panel(project_root: Path, target: str) -> None:
    st.subheader("Real-data benchmark")
    path = project_root / "reports/loop/aggregated.json"
    if not path.is_file():
        st.caption("No real benchmark results found.")
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"{path}: could not read benchmark JSON: {exc}")
        return
    if payload.get("data_origin") != "REAL" or not payload.get("dataset_ids") or not payload.get("dataset_checksums"):
        st.error(f"{path}: benchmark JSON is missing verified REAL dataset provenance")
        return
    st.success("REAL DATA · benchmark values loaded from reports/loop/aggregated.json")
    by_target = payload.get("aggregate_by_target", {}).get(target, {})
    rows = [
        row for row in by_target.get("by_assay_condition_strategy", [])
        if row.get("condition") == "as_is"
    ]
    if not rows:
        st.caption("No real benchmark entries are recorded for the selected target.")
        return
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("The oracle-sign baseline uses orientation from the full assay labels and is deliberately favorable; "
               "cross-assay comparisons remain descriptive at the recorded assay count.")


def _demo_metrics_json(
    *,
    labels: dict[tuple[str, int, str, str], float],
    histories: dict[str, list[tuple[str, int, str, str]]],
    metadata: dict[str, Any],
    objective: str,
    top_q: float,
) -> dict[str, Any]:
    all_keys = sorted(labels)
    values = np.asarray([labels[key] for key in all_keys], dtype=np.float64)
    top_keys = top_q_keys(all_keys, values, top_q, objective)
    rows = []
    for strategy in ("adaptive_full", "random", "zeroshot_naive_sign"):
        queried = histories.get(strategy, [])
        if not queried:
            continue
        unique_queried = list(dict.fromkeys(queried))
        histories[strategy][:] = unique_queried
        top_key_set = set(top_keys)
        hits = sum(key in top_key_set for key in unique_queried)
        rows.append({
            "strategy": strategy,
            "experiments": len(unique_queried),
            "hits_in_top_q": hits,
            "EF_at_budget": enrichment_factor_vectorized(unique_queried, top_keys, top_q),
        })
    artifact = {
        "data_origin": "REAL",
        "dataset_ids": metadata["dataset_ids"],
        "dataset_checksums": metadata["dataset_checksums"],
        "assay_id": metadata["assay_id"],
        "objective": objective,
        "top_q": top_q,
        "rows": rows,
    }
    return json.loads(json.dumps(artifact, sort_keys=True, allow_nan=False))


def _run_live_demo_round(
    *,
    state_path: Path,
    pool: pd.DataFrame,
    labels: dict[tuple[str, int, str, str], float],
    metadata: dict[str, Any],
    objective: str,
    batch_size: int,
    demo_key: str,
) -> dict[str, Any]:
    memory = st.session_state[demo_key]
    config = load_config()
    round_index = len(memory["curve"])
    seed = int(config["seed_base"]) + round_index
    # Baseline choices use only pool features, objective, deterministic seeds, and their own queried keys.
    baseline_config = {
        "ucb_beta": float(config["ucb_beta"]),
        "explore_frac": float(config["explore_frac"]),
        "max_per_position": int(config["max_per_position"]),
    }
    anchor = pool[ANCHOR_COLUMN_BY_TARGET[memory["target"]]].to_numpy(dtype=np.float64)
    for strategy in ("random", "zeroshot_naive_sign"):
        proposed = propose_strategy(
            strategy,
            pool,
            memory["histories"][strategy],
            None,
            objective,
            batch_size,
            baseline_config,
            seed,
            anchor_values=anchor,
        )
        for row in proposed.itertuples(index=False):
            key = (str(row.protein_id), int(row.position), str(row.wt), str(row.mut))
            if key not in labels:
                raise LabLoopPageError(f"baseline selected key outside the verified assay intersection: {key}")
            memory["histories"][strategy].append(key)

    adaptive_batch = propose_state(state_path, k=batch_size)
    adaptive_keys = [
        (str(row.protein_id), int(row.position), str(row.wt), str(row.mut))
        for row in adaptive_batch.itertuples(index=False)
    ]
    if not adaptive_keys:
        metrics = _demo_metrics_json(
            labels=labels, histories=memory["histories"], metadata=metadata,
            objective=objective, top_q=float(config["top_q"]),
        )
        metrics["progress"] = list(memory["progress"])
        return metrics
    missing = [key for key in adaptive_keys if key not in labels]
    if missing:
        raise LabLoopPageError(f"adaptive policy selected keys without a verified DMS measurement: {missing[:3]}")
    result_path = _temporary_path(".csv")
    try:
        pd.DataFrame([
            {"protein_id": key[0], "position": key[1], "wt": key[2], "mut": key[3],
             "value": labels[key], "assay_id": metadata["assay_id"]}
            for key in adaptive_keys
        ]).to_csv(result_path, index=False)
        ingest_state(state_path, result_path)
    finally:
        result_path.unlink(missing_ok=True)
    memory["histories"]["adaptive_full"].extend(adaptive_keys)
    memory["curve"].append({"round": round_index + 1})
    metrics = _demo_metrics_json(
        labels=labels, histories=memory["histories"], metadata=metadata,
        objective=objective, top_q=float(config["top_q"]),
    )
    memory["progress"].extend({"round": round_index + 1, **row} for row in metrics["rows"])
    metrics["progress"] = list(memory["progress"])
    return json.loads(json.dumps(metrics, sort_keys=True, allow_nan=False))


def _render_live_demo(
    *,
    project_root: Path,
    data_root: Path,
    inventory: dict[str, Any],
    pool: pd.DataFrame,
    pool_path: Path,
    protein_id: str,
    target: str,
    assay: dict[str, Any],
    objective: str,
    batch_size: int,
    assay_key: str,
) -> None:
    st.subheader("Retrospective measured DMS replay")
    demo_key = "lab_loop_demo_" + hashlib.sha256(assay_key.encode("utf-8")).hexdigest()[:16]
    memory = st.session_state.get(demo_key)
    if not isinstance(memory, dict) or memory.get("session_key") != assay_key:
        st.caption("The verified measured DMS assay is loaded from its source when you start the replay.")
        if not st.button("Load verified assay and start measured-data replay", key=f"start_{demo_key}"):
            return
        try:
            with st.spinner("Downloading and verifying the ProteinGym assay..."):
                labels, metadata = _load_case_study_labels(data_root, inventory, assay, pool)
            state_path = _new_session(
                pool_path=pool_path,
                inventory_path=project_root / "docs/loop/DATA_INVENTORY.json",
                protein_id=protein_id,
                target=target,
                objective=objective,
                candidate_keys=sorted(labels),
            )
        except (LabLoopPageError, LoopStateError, ValueError) as exc:
            st.error(f"Could not start the measured-data replay: {exc}")
            return
        st.session_state[demo_key] = {
            "session_key": assay_key,
            "state_path": str(state_path),
            "labels": labels,
            "metadata": metadata,
            "protein_id": protein_id,
            "target": target,
            "objective": objective,
            "histories": {name: [] for name in ("adaptive_full", "random", "zeroshot_naive_sign")},
            "curve": [],
            "progress": [],
            "metrics_json": None,
        }
        st.rerun()
        return
    labels = memory["labels"]
    metadata = memory["metadata"]
    st.success("REAL DATA · verified DMS assay loaded")
    st.caption(f"Scored variants with measured DMS labels: {metadata['label_rows_in_intersection']} of "
               f"{metadata['scored_pool_rows']}")
    label_keys = set(labels)
    pool_keys = pool.loc[:, list(MUTATION_KEY_COLUMNS)].apply(tuple, axis=1)
    demo_pool = pool.loc[pool_keys.isin(label_keys)].copy().sort_values(
        list(MUTATION_KEY_COLUMNS), kind="mergesort"
    ).reset_index(drop=True)
    if demo_pool.empty:
        st.error("No DMS labels intersect the verified scored candidate pool for this assay.")
        return
    state_path = Path(memory["state_path"])
    if st.button("Run next round", key=f"round_{demo_key}"):
        try:
            memory["metrics_json"] = _run_live_demo_round(
                state_path=state_path,
                pool=demo_pool,
                labels=memory["labels"],
                metadata=memory["metadata"],
                objective=objective,
                batch_size=batch_size,
                demo_key=demo_key,
            )
        except (LoopStateError, LabLoopPageError, ValueError) as exc:
            st.error(f"Measured-data replay round failed: {exc}")
    metrics = memory.get("metrics_json")
    if isinstance(metrics, dict) and metrics.get("data_origin") == "REAL":
        st.caption("REAL DATA · current measured-label comparison")
        rows = metrics["rows"]
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        progress = metrics.get("progress", [])
        if progress:
            figure = px.line(
                pd.DataFrame(progress), x="experiments", y="hits_in_top_q", color="strategy", markers=True,
                title="Observed discovery progress on the real DMS assay",
            )
            st.plotly_chart(figure, width="stretch")


def _render_accession_prediction_panel(
    project_root: Path, accession: str | None
) -> tuple[str | None, pd.DataFrame | None]:
    if accession is None:
        st.info("Enter a UniProt accession on the Choose protein page to view this workspace.")
        return None, None
    accession = accession.strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{6,10}", accession):
        st.error("Enter a UniProt accession using 6–10 uppercase letters and digits.")
        return None, None

    try:
        frame, source_path, is_demo = _load_accession_predictions(project_root, accession)
    except LabLoopPageError as exc:
        st.error(str(exc))
        return accession, None
    if is_demo:
        st.caption("DEMO - NOT REAL")
    st.caption(f"Prediction table: {source_path}")

    if "position" not in frame or frame["position"].dropna().empty:
        st.caption(f"No mutation positions are available for {accession}.")
        return accession, frame
    missing_keys = {"wt", "mut"} - set(frame.columns)
    if missing_keys:
        st.caption(f"Mutation keys are unavailable for {accession}: {', '.join(sorted(missing_keys))}.")
        return accession, frame
    max_position = int(frame["position"].max())
    default_range = (1, min(100, max_position))
    range_key = f"lab_loop_position_range_{accession}"
    selected_key = f"lab_loop_selected_position_{accession}"
    controls = st.columns((3, 1))
    if max_position > 1:
        position_range = controls[0].slider(
            "Position range",
            min_value=1,
            max_value=max_position,
            value=default_range,
            key=range_key,
        )
    else:
        position_range = (1, max_position)
        controls[0].caption("Position range: 1")
    selected_position = controls[1].number_input(
        "Structure highlight position",
        min_value=1,
        max_value=max_position,
        value=1,
        step=1,
        key=selected_key,
    )

    ddg_tab, impact_tab = st.tabs(("ddG heatmap", "Impact heatmap"))
    with ddg_tab:
        if "ddg_pred" not in frame:
            st.caption(f"ddg_pred is not available for {accession}.")
        else:
            figure = _mutation_heatmap_figure(frame, "ddg_pred", position_range, accession)
            st.plotly_chart(figure, width="stretch", key=f"lab_loop_ddg_{accession}")
    with impact_tab:
        st.caption("p_impact: model probability for the damaging class (0 to 1)")
        if "p_impact" not in frame:
            st.caption(f"p_impact is not available for {accession}.")
        else:
            figure = _mutation_heatmap_figure(frame, "p_impact", position_range, accession)
            st.plotly_chart(figure, width="stretch", key=f"lab_loop_impact_{accession}")

    st.subheader("3D structure · py3Dmol")
    local_structure = project_root / "demo_data/structures" / f"{accession}.pdb"
    if local_structure.is_file():
        try:
            pdb_text = local_structure.read_text(encoding="utf-8")
            structure_error = None
        except (OSError, UnicodeError) as exc:
            pdb_text, structure_error = None, f"Could not read {local_structure}: {exc}"
    else:
        pdb_text, structure_error = load_alpha_fold_pdb(
            accession, project_root / "data/raw/alphafold"
        )
    if structure_error:
        st.caption(structure_error)
    elif pdb_text:
        structure_metrics = [name for name in ("ddg_pred", "p_impact") if name in frame]
        if not structure_metrics:
            st.caption(f"No prediction values are available to color the {accession} structure.")
        else:
            metric_labels = {
                "ddg_pred": "Predicted stability change (ddG)",
                "p_impact": "Damaging-class probability (p_impact)",
            }
            structure_metric = st.radio(
                "Color residues by",
                structure_metrics,
                format_func=lambda metric: metric_labels[metric],
                horizontal=True,
                key=f"lab_loop_structure_metric_{accession}",
            )
            try:
                _render_structure(pdb_text, frame, structure_metric, int(selected_position))
            except (ImportError, ValueError) as exc:
                st.caption(f"3D structure unavailable: {exc}")
    else:
        st.caption(f"3D structure unavailable for {accession}.")
    return accession, frame


def _manifest_file(project_root: Path, value: Any, label: str) -> Path:
    relative = Path(str(value))
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise LabLoopPageError(f"Unsafe {label} path in the MaveDB manifest: {value}")
    path = (project_root / relative).resolve()
    try:
        path.relative_to(project_root.resolve())
    except ValueError as exc:
        raise LabLoopPageError(f"Unsafe {label} path in the MaveDB manifest: {value}") from exc
    return path


def _build_mavedb_score_pool(
    project_root: Path, accession: str
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if accession not in MAVEDB_SCORE_ACCESSIONS:
        raise LabLoopPageError(f"No bundled MaveDB assay is configured for {accession}")
    manifest_path = project_root / "demo_data/mavedb_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise LabLoopPageError(f"MaveDB assay manifest is missing or unreadable: {manifest_path}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise LabLoopPageError(f"Unsupported MaveDB assay manifest: {manifest_path}")
    assay = manifest.get("assays", {}).get(accession)
    if not isinstance(assay, dict):
        raise LabLoopPageError(f"MaveDB assay metadata is missing for {accession}: {manifest_path}")

    source_path = _manifest_file(project_root, assay.get("source_file"), "source data")
    prediction_path = _manifest_file(project_root, assay.get("prediction_file"), "prediction table")
    for path, digest_key, label in (
        (source_path, "source_sha256", "MaveDB score CSV"),
        (prediction_path, "prediction_sha256", "generated prediction table"),
    ):
        if not path.is_file():
            raise LabLoopPageError(f"{label} is missing: {path}")
        if _sha256_file(path) != assay.get(digest_key):
            raise LabLoopPageError(f"{label} checksum mismatch: {path}")

    try:
        raw = pd.read_csv(source_path)
        predictions = pd.read_parquet(prediction_path)
    except (OSError, UnicodeError, ValueError, ImportError) as exc:
        raise LabLoopPageError(f"Could not read verified MaveDB inputs for {accession}: {exc}") from exc

    required_source = {"hgvs_pro", str(assay.get("score_column", ""))}
    missing_source = required_source - set(raw.columns)
    if missing_source:
        raise LabLoopPageError(
            f"{source_path}: MaveDB score CSV is missing columns {sorted(missing_source)}"
        )
    if len(raw) != assay.get("variant_rows"):
        raise LabLoopPageError(
            f"{source_path}: expected {assay.get('variant_rows')} rows, found {len(raw)}"
        )
    scores = pd.to_numeric(raw[str(assay["score_column"])], errors="coerce")
    invalid_scores = raw[str(assay["score_column"])].notna() & scores.isna()
    if invalid_scores.any():
        raise LabLoopPageError(f"{source_path}: non-numeric MaveDB scores are present")
    finite_scores = np.isfinite(scores.to_numpy(dtype=float))
    if int(finite_scores.sum()) != assay.get("finite_score_rows"):
        raise LabLoopPageError(f"{source_path}: finite-score count does not match the manifest")

    required_predictions = {"protein_id", "position", "wt", "mut", "ddg_pred"}
    missing_predictions = required_predictions - set(predictions.columns)
    if missing_predictions:
        raise LabLoopPageError(
            f"{prediction_path}: prediction table is missing columns {sorted(missing_predictions)}"
        )
    predictions = predictions.loc[
        predictions["protein_id"].astype(str).eq(accession),
        ["protein_id", "position", "wt", "mut", "ddg_pred"]
        + (["p_impact"] if "p_impact" in predictions.columns else []),
    ].copy()
    if len(predictions) != assay.get("prediction_rows"):
        raise LabLoopPageError(f"{prediction_path}: prediction row count does not match the manifest")
    predictions["position"] = pd.to_numeric(predictions["position"], errors="coerce")
    predictions["ddg_pred"] = pd.to_numeric(predictions["ddg_pred"], errors="coerce")
    if predictions[["position", "ddg_pred"]].isna().any().any():
        raise LabLoopPageError(f"{prediction_path}: invalid position or ddg_pred values are present")
    if not np.isfinite(predictions[["position", "ddg_pred"]].to_numpy(dtype=float)).all():
        raise LabLoopPageError(f"{prediction_path}: non-finite position or ddg_pred values are present")
    if predictions["position"].mod(1).ne(0).any():
        raise LabLoopPageError(f"{prediction_path}: non-integer mutation positions are present")
    predictions["position"] = predictions["position"].astype("int64")
    if predictions[["wt", "mut"]].isna().any().any():
        raise LabLoopPageError(f"{prediction_path}: missing wild-type or mutant residues are present")
    if predictions.duplicated(["protein_id", "position", "wt", "mut"]).any():
        raise LabLoopPageError(f"{prediction_path}: duplicate mutation keys are present")

    wild_type_by_position = (
        predictions.groupby("position", sort=False)["wt"].nunique(dropna=False)
    )
    if wild_type_by_position.gt(1).any():
        raise LabLoopPageError(f"{prediction_path}: inconsistent wild-type residues are present")
    wild_types = predictions.drop_duplicates("position").set_index("position")["wt"].astype(str)

    offset = int(assay["domain_offset"])
    domain_length = int(assay["domain_length"])
    if (
        int(assay["domain_first_position"]) != offset + 1
        or int(assay["domain_last_position"]) != offset + domain_length
    ):
        raise LabLoopPageError(f"{manifest_path}: inconsistent MaveDB domain offset metadata for {accession}")

    labels: list[dict[str, Any]] = []
    wild_type_rows = 0
    for hgvs_value, score in zip(raw["hgvs_pro"], scores, strict=True):
        hgvs = str(hgvs_value)
        if hgvs == "p.=":
            wild_type_rows += 1
            continue
        match = MAVEDB_HGVS_PRO.fullmatch(hgvs)
        if match is None:
            raise LabLoopPageError(f"{source_path}: unsupported HGVS protein variant {hgvs!r}")
        reference3, domain_position_text, alternate3 = match.groups()
        domain_position = int(domain_position_text)
        if not 1 <= domain_position <= domain_length:
            raise LabLoopPageError(f"{source_path}: domain position is out of range in {hgvs!r}")
        position = domain_position + offset
        reference = THREE_TO_ONE.get(reference3)
        alternate = "*" if alternate3 == "Ter" else THREE_TO_ONE.get(alternate3)
        if reference is None or alternate is None:
            raise LabLoopPageError(f"{source_path}: unsupported amino-acid variant {hgvs!r}")
        if wild_types.get(position) != reference:
            raise LabLoopPageError(
                f"{source_path}: {hgvs} does not match the wild-type residue at {accession}:{position}"
            )
        if alternate == "*" or alternate == reference or not np.isfinite(float(score)):
            continue
        labels.append({
            "protein_id": accession,
            "position": position,
            "wt": reference,
            "mut": alternate,
            "value": float(score),
            "mavedb_hgvs_pro": hgvs,
        })
    if wild_type_rows != 1:
        raise LabLoopPageError(f"{source_path}: expected one wild-type row, found {wild_type_rows}")
    if len(labels) != assay.get("scored_missense_rows"):
        raise LabLoopPageError(f"{source_path}: scored missense count does not match the manifest")

    label_frame = pd.DataFrame(labels)
    keys = ["protein_id", "position", "wt", "mut"]
    if label_frame.duplicated(keys).any():
        raise LabLoopPageError(f"{source_path}: duplicate measured mutation keys are present")
    prediction_keys = set(predictions[keys].itertuples(index=False, name=None))
    label_keys = set(label_frame[keys].itertuples(index=False, name=None))
    missing_keys = label_keys - prediction_keys
    if missing_keys:
        raise LabLoopPageError(
            f"{source_path}: {len(missing_keys)} measured variants are missing from the generated prediction table"
        )

    score_pool = predictions.merge(label_frame, on=keys, how="inner", validate="one_to_one")
    score_pool["Mutation"] = [
        f"{row.wt}{int(row.position)}{row.mut}"
        for row in score_pool.itertuples(index=False)
    ]
    score_pool["assay_urn"] = assay["urn"]
    score_pool = score_pool.sort_values(
        ["position", "wt", "mut"], kind="mergesort"
    ).reset_index(drop=True)
    assay = {
        **assay,
        "assay_method": manifest["assay_method"],
        "publication": manifest["publication"],
        "license": manifest["license"],
        "score_description": manifest["score_description"],
    }
    return score_pool, assay


def _build_mavedb_batch(
    score_pool: pd.DataFrame,
    *,
    batch_size: int,
    objective: str,
    excluded_keys: set[tuple[str, int, str, str]] | None = None,
) -> pd.DataFrame:
    if batch_size < 1:
        raise ValueError("Batch size must be at least one")
    if objective not in {"maximize", "minimize"}:
        raise ValueError(f"Unsupported assay objective: {objective}")
    candidates = score_pool
    if excluded_keys:
        keys = candidates[["protein_id", "position", "wt", "mut"]].apply(tuple, axis=1)
        candidates = candidates.loc[~keys.isin(excluded_keys)]
    return candidates.sort_values(
        ["ddg_pred", "position", "wt", "mut"],
        ascending=[objective == "maximize", True, True, True],
        kind="mergesort",
    ).head(batch_size)


def _render_mavedb_score_loop(project_root: Path, accession: str) -> None:
    st.subheader("Lab Loop")
    try:
        score_pool, assay = _build_mavedb_score_pool(project_root, accession)
    except LabLoopPageError as exc:
        st.error(str(exc))
        return

    st.success(f"MEASURED DMS DATA · MaveDB {assay['urn']}")
    st.caption(f"{assay['display_name']}. {assay['score_description']}")
    st.caption(
        f"SAM domain only · canonical 1-based positions "
        f"{assay['domain_first_position']}–{assay['domain_last_position']} · "
        f"{len(score_pool):,} scored missense variants mapped to the generated prediction table."
    )
    st.caption(
        f"Assay: {assay['assay_method']} · {assay['publication']} · "
        f"license: {assay['license']}."
    )
    st.caption(f"Source: {assay['source_url']}")
    st.caption(
        "Experiment ranking uses the computational ddG predictions; MaveDB scores are "
        "revealed only when measured outcomes are recorded."
    )

    objective = st.selectbox(
        "Assay objective",
        ("maximize", "minimize"),
        key=f"lab_loop_mavedb_objective_{accession}",
    )
    config = load_config()
    max_batch_size = max(1, min(100, len(score_pool)))
    batch_size = st.number_input(
        "Batch size",
        min_value=1,
        max_value=max_batch_size,
        value=min(int(config["batch_size"]), max_batch_size),
        step=1,
        key=f"lab_loop_mavedb_batch_size_{accession}",
    )
    st.download_button(
        "Download measured MaveDB score table",
        score_pool[
            [
                "protein_id", "position", "wt", "mut", "value",
                "mavedb_hgvs_pro", "assay_urn",
            ]
        ].to_csv(index=False).encode("utf-8"),
        file_name=f"{accession}_mavedb_sam_scores.csv",
        mime="text/csv",
        key=f"lab_loop_mavedb_download_{accession}",
    )

    session_key = f"lab_loop_mavedb_session_{accession}"
    if st.button(
        "Start or reset measured-data session",
        key=f"lab_loop_mavedb_start_{accession}",
    ):
        st.session_state[session_key] = {"objective": objective, "rounds": []}
    session = st.session_state.get(session_key)
    if not isinstance(session, dict):
        st.caption("Start a session to propose the first experiment batch.")
        return

    rounds = session.get("rounds")
    if not isinstance(rounds, list):
        st.error("The saved measured-data session has an invalid round history.")
        return
    objective_matches = session.get("objective") == objective
    previous_round_recorded = not rounds or bool(rounds[-1].get("recorded"))
    if not objective_matches:
        st.caption("Reset the session to change its assay objective.")
    elif not previous_round_recorded:
        st.caption("Record the current round's measured outcomes before proposing the next round.")

    if st.button(
        "Propose next experiments",
        key=f"lab_loop_mavedb_propose_{accession}",
        disabled=not objective_matches or not previous_round_recorded,
    ):
        excluded = {
            (accession, int(candidate["position"]), str(candidate["wt"]), str(candidate["mut"]))
            for round_data in rounds
            for candidate in round_data["candidates"]
        }
        batch = _build_mavedb_batch(
            score_pool,
            batch_size=int(batch_size),
            objective=str(session["objective"]),
            excluded_keys=excluded,
        )
        if batch.empty:
            st.caption("No unproposed measured variants remain in this assay.")
        else:
            hidden_outcomes = batch.drop(
                columns=["value", "mavedb_hgvs_pro", "assay_urn"]
            )
            rounds.append({
                "candidates": hidden_outcomes.to_dict("records"),
                "recorded": False,
            })

    measured_values = {
        (str(row.protein_id), int(row.position), str(row.wt), str(row.mut)): (
            float(row.value), str(row.mavedb_hgvs_pro)
        )
        for row in score_pool.itertuples(index=False)
    }
    for round_index, round_data in enumerate(rounds, start=1):
        st.subheader(f"Next experiments · round {round_index}")
        if round_data.get("recorded"):
            st.subheader(f"Measured outcomes · round {round_index}")
            st.dataframe(
                pd.DataFrame(round_data["outcomes"]),
                width="stretch",
                hide_index=True,
            )
            continue

        candidates = round_data.get("candidates")
        if not isinstance(candidates, list):
            st.error(f"Round {round_index} has an invalid candidate list.")
            return
        st.dataframe(pd.DataFrame(candidates), width="stretch", hide_index=True)
        if st.button(
            f"Record measured outcomes · round {round_index}",
            key=f"lab_loop_mavedb_record_{accession}_{round_index}",
        ):
            outcomes = []
            for candidate in candidates:
                key = (
                    str(candidate["protein_id"]), int(candidate["position"]),
                    str(candidate["wt"]), str(candidate["mut"]),
                )
                if key not in measured_values:
                    st.error(f"No measured MaveDB outcome is available for {candidate['Mutation']}.")
                    return
                value, hgvs = measured_values[key]
                outcomes.append({**candidate, "value": value, "mavedb_hgvs_pro": hgvs})
            round_data["outcomes"] = outcomes
            round_data["recorded"] = True
            st.rerun()


def render_lab_loop(
    streamlit_module: Any, project_root: Path, *, accession: str | None = None,
    disclaimer: str | None = None,
) -> None:
    """Render the real-data Lab Loop workspace."""
    global st
    st = streamlit_module
    del disclaimer
    selected_accession = accession or st.session_state.get("selected_protein")
    _render_lab_loop_content(project_root, selected_accession)
    st.caption("Computational predictions.")


def _render_lab_loop_content(project_root: Path, selected_accession: str | None) -> None:
    accession, predictions = _render_accession_prediction_panel(project_root, selected_accession)
    if accession is None or predictions is None:
        return
    if accession in MAVEDB_SCORE_ACCESSIONS:
        _render_mavedb_score_loop(project_root, accession)
        return
    try:
        inventory = _inventory(project_root)
        data_root = _data_root(project_root, inventory)
    except LabLoopPageError as exc:
        st.error(str(exc))
        _render_benchmark_panel(project_root, "stability")
        return

    try:
        protein_registry = discover_protein_registry(project_root)
    except ProteinDataLoadError as exc:
        st.error(f"Protein registry is unavailable: {exc}")
        return
    protein_id = accession
    if protein_id not in protein_registry:
        st.caption(f"No verified assay-backed Lab Loop is available for {protein_id}.")
        return
    protein_record = protein_registry[protein_id]
    if protein_record["error"]:
        st.error(f"{protein_record['display_name']} ({protein_id}): {protein_record['error']}")
        return
    if protein_record["status"] != "available":
        message = f"{protein_record['display_name']} ({protein_id}): verified Lab Loop data is unavailable."
        LOGGER.warning(message)
        st.error(message)
        return
    available_targets = sorted({
        assay["target"] for assay in _case_study_assays(inventory, protein_id, "stability") +
        _case_study_assays(inventory, protein_id, "function")
    })
    if not available_targets:
        st.error(f"No verified case-study assay is recorded for {protein_id}.")
        return
    default_target = "stability" if "stability" in available_targets else available_targets[0]
    target = st.selectbox("Target", available_targets, index=available_targets.index(default_target), key="lab_loop_target")
    assays = _case_study_assays(inventory, protein_id, target)
    if not assays:
        st.error(f"No verified DMS assay is recorded for {protein_id} target {target}.")
        return
    preferred_assay = "PTEN_HUMAN_Matreyek_2021" if protein_id == "P60484" and target == "stability" else None
    assay_ids = [str(assay["assay_id"]) for assay in assays]
    assay_index = assay_ids.index(preferred_assay) if preferred_assay in assay_ids else 0
    assay_id = st.selectbox("Measured DMS assay", assay_ids, index=assay_index, key="lab_loop_assay")
    assay = next(entry for entry in assays if entry["assay_id"] == assay_id)
    objective = st.selectbox("Assay objective", ("maximize", "minimize"), key="lab_loop_objective")

    try:
        pool = _load_verified_pool(project_root, data_root, protein_id, target)
    except LabLoopPageError as exc:
        st.error(str(exc))
        _render_benchmark_panel(project_root, target)
        return
    st.success("REAL DATA · provenance-verified frozen Tier-1 candidate pool")
    st.caption(f"Candidate variants: {len(pool)} · protein: {protein_id} · target: {target}")
    config = load_config()
    batch_size = st.number_input(
        "Batch size", min_value=1, max_value=max(1, min(100, len(pool))),
        value=min(int(config["batch_size"]), max(1, min(100, len(pool)))), step=1,
        key="lab_loop_batch_size",
    )
    pool_path = data_root / "processed"
    inventory_path = project_root / "docs/loop/DATA_INVENTORY.json"
    manual_key = f"{protein_id}|{target}|{objective}"
    manual_sessions = st.session_state.setdefault("lab_loop_manual_sessions", {})
    manual = manual_sessions.get(manual_key)

    with st.expander("Bring your own assay results", expanded=True):
        uploaded_state = st.file_uploader("Upload resumable state JSON", type=("json",), key="lab_loop_state_upload")
        if uploaded_state is not None and st.button("Load uploaded session", key="lab_loop_state_load"):
            try:
                restored_path = _temporary_path(".json")
                restored_path.write_bytes(uploaded_state.getvalue())
                restored_status = session_status(restored_path)
                if (restored_status["protein_id"], restored_status["target"], restored_status["objective"]) != (
                    protein_id, target, objective
                ):
                    raise LabLoopPageError("uploaded session protein, target, or objective differs from current selections")
                manual_sessions[manual_key] = {
                    "session_key": manual_key, "state_path": str(restored_path),
                }
                manual = manual_sessions[manual_key]
                st.success("Loaded and verified the uploaded real-data session.")
            except (LoopStateError, LabLoopPageError, OSError, ValueError) as exc:
                st.error(f"Could not load uploaded state: {exc}")
        if st.button("Start or reset real-data session", key="lab_loop_start_session"):
            try:
                state_path = _new_session(
                    pool_path=pool_path, inventory_path=inventory_path,
                    protein_id=protein_id, target=target, objective=objective,
                )
                manual_sessions[manual_key] = {
                    "session_key": manual_key, "state_path": str(state_path),
                }
                manual = manual_sessions[manual_key]
                st.success("Started a new session from the verified real pool.")
            except (LoopStateError, LabLoopPageError, ValueError) as exc:
                st.error(f"Could not start session: {exc}")
        if not isinstance(manual, dict) or manual.get("session_key") != manual_key:
            st.caption("Start a session to propose variants and ingest your measured assay results.")
        else:
            state_path = Path(manual["state_path"])
            uploaded = st.file_uploader("Upload measured results CSV", type=("csv",), key="lab_loop_results_upload")
            allow_partial = st.checkbox("Accept valid rows and report invalid rows", value=False, key="lab_loop_allow_partial")
            if uploaded is not None:
                csv_path = _temporary_path(".csv")
                try:
                    uploaded_bytes = uploaded.getvalue()
                    csv_path.write_bytes(uploaded_bytes)
                    valid, report = load_observations(csv_path, pool)
                    st.caption(f"REAL DATA · user-supplied results SHA-256: {_sha256_bytes(uploaded_bytes)}")
                    if report.empty:
                        st.success("Uploaded assay rows pass candidate-pool validation.")
                    else:
                        st.dataframe(report, width="stretch", hide_index=True)
                    if not valid.empty:
                        st.dataframe(valid, width="stretch", hide_index=True)
                    if st.button("Ingest validated measurements", key="lab_loop_ingest"):
                        count, ingestion_report = ingest_state(state_path, csv_path, allow_partial=allow_partial)
                        has_errors = (
                            not ingestion_report.empty and ingestion_report["severity"].eq("error").any()
                        )
                        if not ingestion_report.empty:
                            st.dataframe(ingestion_report, width="stretch", hide_index=True)
                        if has_errors and not allow_partial:
                            st.error("Ingestion refused invalid rows. Review the row report or explicitly accept valid rows only.")
                        else:
                            st.success(f"Ingested measured variants: {count}")
                except (LoopStateError, UnicodeError, OSError, pd.errors.ParserError, ValueError) as exc:
                    st.error(f"Uploaded results CSV could not be read or validated: {exc}")
                finally:
                    csv_path.unlink(missing_ok=True)

            if st.button("Propose next experiments", key="lab_loop_propose"):
                try:
                    batch = propose_state(state_path, k=int(batch_size))
                    last_batches = st.session_state.setdefault("lab_loop_last_batches", {})
                    last_batches[manual_key] = batch.to_dict("records")
                except (LoopStateError, ValueError) as exc:
                    st.error(f"Could not propose next batch: {exc}")
            latest = st.session_state.get("lab_loop_last_batches", {}).get(manual_key)
            if isinstance(latest, list):
                batch_frame = pd.DataFrame(latest)
                st.subheader("Next experiments")
                st.dataframe(batch_frame, width="stretch", hide_index=True)
                st.download_button(
                    "Download batch CSV", batch_frame.to_csv(index=False).encode("utf-8"),
                    file_name="lab_loop_next_batch.csv", mime="text/csv", key="lab_loop_batch_download",
                )

            try:
                status = session_status(state_path)
                diagnostics = session_diagnostics(state_path)
                st.subheader("Assay adapter")
                st.write(f"Labeled measurements: {status['n_labeled']}")
                st.caption("REAL DATA · measured labels")
                direction = status["direction"]
                st.markdown(f"**Direction state:** `{direction['state']}`")
                st.write(f"Spearman rho: {direction['rho']} · bootstrap CI: [{direction['ci_low']}, {direction['ci_high']}]")
                if status["adapter"] is not None:
                    st.write(f"Adapter hyperparameters: `{status['adapter']}`")
                labeled_predictions = pd.DataFrame(diagnostics["labeled_predictions"])
                if not labeled_predictions.empty:
                    st.plotly_chart(
                        px.scatter(labeled_predictions, x="measured", y="predicted",
                                   title="Measured versus adapter-predicted labeled variants"),
                        width="stretch",
                    )
                uncertainty = np.asarray(diagnostics["pool_epistemic_std"], dtype=np.float64)
                if uncertainty.size:
                    st.plotly_chart(
                        px.histogram(pd.DataFrame({"epistemic_std": uncertainty}), x="epistemic_std",
                                     title="Epistemic uncertainty across the verified pool"),
                        width="stretch",
                    )
                elif not status["n_labeled"]:
                    st.caption("Prior uncertainty is available to the acquisition policy; ingest assay measurements to display its posterior distribution.")
                exported = _temporary_path(".json")
                try:
                    export_state(state_path, exported)
                    st.download_button(
                        "Download resumable state JSON", exported.read_bytes(),
                        file_name="lab_loop_state.json", mime="application/json", key="lab_loop_state_download",
                    )
                finally:
                    exported.unlink(missing_ok=True)
            except (LoopStateError, ValueError) as exc:
                st.error(f"Could not verify active session: {exc}")

    assay_key = f"{protein_id}|{target}|{assay_id}|{objective}|{batch_size}"
    with st.expander("Retrospective measured DMS replay", expanded=False):
        _render_live_demo(
            project_root=project_root,
            data_root=data_root,
            inventory=inventory,
            pool=pool,
            pool_path=pool_path,
            protein_id=protein_id,
            target=target,
            assay=assay,
            objective=objective,
            batch_size=int(batch_size),
            assay_key=assay_key,
        )

    _render_benchmark_panel(project_root, target)
