"""Real-data Lab Loop page and DMS-oracle demonstration."""
from __future__ import annotations

from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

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


class LabLoopPageError(ValueError):
    """The page cannot load or verify the selected real-data inputs."""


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
        raise LabLoopPageError(f"{root}: real data root does not exist; set XYNAPSE_DATA_ROOT to the verified data folder")
    return root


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
        st.info("no real benchmark results found")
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
    st.caption(f"Dataset IDs: {', '.join(payload['dataset_ids'])} · SHA-256 provenance: "
               f"{json.dumps(payload['dataset_checksums'], sort_keys=True)}")
    by_target = payload.get("aggregate_by_target", {}).get(target, {})
    rows = [
        row for row in by_target.get("by_assay_condition_strategy", [])
        if row.get("condition") == "as_is"
    ]
    if not rows:
        st.info("No real benchmark entries are recorded for the selected target.")
        return
    st.caption(f"Primary metric: {payload.get('primary_metric')} · cross-assay inference: "
               f"{payload.get('cross_assay_inference', {}).get(target, 'not reported')}")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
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
        hits = sum(key in set(top_keys) for key in queried)
        rows.append({
            "strategy": strategy,
            "experiments": len(queried),
            "hits_in_top_q": hits,
            "EF_at_budget": enrichment_factor_vectorized(queried, top_keys, top_q),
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
    st.subheader("Live DMS-oracle demonstration")
    st.info("Real measured DMS values act as a sealed simulated lab for this demonstration. This is not a wet-lab run.")
    try:
        labels, metadata = _load_case_study_labels(data_root, inventory, assay, pool)
    except LabLoopPageError as exc:
        st.error(str(exc))
        return
    st.success(f"REAL DATA · {metadata['assay_id']} · archive and assay-member checksums verified")
    st.caption(f"Scored variants with measured DMS labels: {metadata['label_rows_in_intersection']} of "
               f"{metadata['scored_pool_rows']} · dataset identifiers and checksums come from DATA_INVENTORY.json")
    label_keys = set(labels)
    pool_keys = pool.loc[:, list(MUTATION_KEY_COLUMNS)].apply(tuple, axis=1)
    demo_pool = pool.loc[pool_keys.isin(label_keys)].copy().sort_values(
        list(MUTATION_KEY_COLUMNS), kind="mergesort"
    ).reset_index(drop=True)
    if demo_pool.empty:
        st.error("No DMS labels intersect the verified scored candidate pool for this assay.")
        return
    demo_key = "lab_loop_demo_" + hashlib.sha256(assay_key.encode("utf-8")).hexdigest()[:16]
    memory = st.session_state.get(demo_key)
    if not isinstance(memory, dict) or memory.get("session_key") != assay_key:
        if st.button("Start or reset live DMS demo", key=f"start_{demo_key}"):
            filtered_keys = sorted(labels)
            state_path = _new_session(
                pool_path=pool_path,
                inventory_path=project_root / "docs/loop/DATA_INVENTORY.json",
                protein_id=protein_id,
                target=target,
                objective=objective,
                candidate_keys=filtered_keys,
            )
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
            st.error(f"Live demo round failed: {exc}")
    metrics = memory.get("metrics_json")
    if isinstance(metrics, dict) and metrics.get("data_origin") == "REAL":
        st.caption(f"REAL DATA · current measured-label comparison · {metrics['assay_id']} · "
                   f"dataset IDs: {', '.join(metrics['dataset_ids'])} · "
                   f"SHA-256 provenance: {json.dumps(metrics['dataset_checksums'], sort_keys=True)}")
        st.dataframe(pd.DataFrame(metrics["rows"]), use_container_width=True, hide_index=True)
        rows = metrics["rows"]
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        progress = metrics.get("progress", [])
        if progress:
            figure = px.line(
                pd.DataFrame(progress), x="experiments", y="hits_in_top_q", color="strategy", markers=True,
                title="Observed discovery progress on the real DMS assay",
            )
            st.plotly_chart(figure, use_container_width=True)


def render_lab_loop(
    streamlit_module: Any, project_root: Path, *, disclaimer: str | None = None
) -> None:
    """Render the real-data Lab Loop multipage view."""
    global st
    st = streamlit_module
    st.header("Lab Loop")
    if disclaimer is None:
        st.markdown("Predictions are computational hypotheses, not experimental findings.")
    else:
        st.warning(disclaimer)
    try:
        inventory = _inventory(project_root)
        data_root = _data_root(project_root, inventory)
    except LabLoopPageError as exc:
        st.error(str(exc))
        _render_benchmark_panel(project_root, "stability")
        return

    case_study_ids = sorted({
        assay["protein_id"] for assay in inventory.get("protein_gym_case_study_assays", [])
        if assay.get("protein_id") in {"P60484", "P04637"}
    })
    protein_index = case_study_ids.index("P60484") if "P60484" in case_study_ids else 0
    protein_id = st.selectbox("Protein", case_study_ids, index=protein_index, key="lab_loop_protein")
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
    processed = inventory["processed_files"]
    pool_checksums = {
        "predictions.parquet": processed["predictions.parquet"]["sha256"],
        "features_tier1.parquet": processed["features_tier1.parquet"]["sha256"],
        "model_artifact_bundle.json": inventory["model_bundle"]["manifest_sha256"],
    }
    st.caption(f"Candidate variants: {len(pool)} · protein: {protein_id} · target: {target} · "
               f"dataset IDs: {protein_id}:{target} · SHA-256: {json.dumps(pool_checksums, sort_keys=True)}")
    config = load_config()
    batch_size = st.number_input(
        "Batch size", min_value=1, max_value=max(1, min(100, len(pool))),
        value=min(int(config["batch_size"]), max(1, min(100, len(pool)))), step=1,
        key="lab_loop_batch_size",
    )
    pool_path = data_root / "processed"
    inventory_path = project_root / "docs/loop/DATA_INVENTORY.json"
    manual_key = f"{protein_id}|{target}|{objective}"
    manual = st.session_state.get("lab_loop_manual_session")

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
                st.session_state["lab_loop_manual_session"] = {
                    "session_key": manual_key, "state_path": str(restored_path),
                }
                manual = st.session_state["lab_loop_manual_session"]
                st.success("Loaded and verified the uploaded real-data session.")
            except (LoopStateError, LabLoopPageError, OSError, ValueError) as exc:
                st.error(f"Could not load uploaded state: {exc}")
        if st.button("Start or reset real-data session", key="lab_loop_start_session"):
            try:
                state_path = _new_session(
                    pool_path=pool_path, inventory_path=inventory_path,
                    protein_id=protein_id, target=target, objective=objective,
                )
                st.session_state["lab_loop_manual_session"] = {
                    "session_key": manual_key, "state_path": str(state_path),
                }
                manual = st.session_state["lab_loop_manual_session"]
                st.success("Started a new session from the verified real pool.")
            except (LoopStateError, LabLoopPageError, ValueError) as exc:
                st.error(f"Could not start session: {exc}")
        if not isinstance(manual, dict) or manual.get("session_key") != manual_key:
            st.info("Start a session to propose variants and ingest your measured assay results.")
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
                        st.dataframe(report, use_container_width=True, hide_index=True)
                    if not valid.empty:
                        st.dataframe(valid, use_container_width=True, hide_index=True)
                    if st.button("Ingest validated measurements", key="lab_loop_ingest"):
                        count, ingestion_report = ingest_state(state_path, csv_path, allow_partial=allow_partial)
                        has_errors = (
                            not ingestion_report.empty and ingestion_report["severity"].eq("error").any()
                        )
                        if not ingestion_report.empty:
                            st.dataframe(ingestion_report, use_container_width=True, hide_index=True)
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
                    st.session_state["lab_loop_last_batch"] = {
                        "session_key": manual_key, "records": batch.to_dict("records"),
                    }
                except (LoopStateError, ValueError) as exc:
                    st.error(f"Could not propose next batch: {exc}")
            latest = st.session_state.get("lab_loop_last_batch")
            if isinstance(latest, dict) and latest.get("session_key") == manual_key:
                batch_frame = pd.DataFrame(latest["records"])
                st.subheader("Next experiments")
                st.dataframe(batch_frame, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download batch CSV", batch_frame.to_csv(index=False).encode("utf-8"),
                    file_name="lab_loop_next_batch.csv", mime="text/csv", key="lab_loop_batch_download",
                )

            try:
                status = session_status(state_path)
                diagnostics = session_diagnostics(state_path)
                st.subheader("Assay adapter")
                st.write(f"Labeled measurements: {status['n_labeled']}")
                st.caption(f"REAL DATA · dataset IDs: {', '.join(status['dataset_ids'])} · "
                           f"SHA-256 provenance: {json.dumps(status['dataset_checksums'], sort_keys=True)}")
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
                        use_container_width=True,
                    )
                uncertainty = np.asarray(diagnostics["pool_epistemic_std"], dtype=np.float64)
                if uncertainty.size:
                    st.plotly_chart(
                        px.histogram(pd.DataFrame({"epistemic_std": uncertainty}), x="epistemic_std",
                                     title="Epistemic uncertainty across the verified pool"),
                        use_container_width=True,
                    )
                elif not status["n_labeled"]:
                    st.info("Prior uncertainty is available to the acquisition policy; ingest assay measurements to display its posterior distribution.")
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
    with st.expander("Live DMS-oracle demonstration", expanded=False):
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
    with st.expander("Limitations"):
        st.markdown(
            "- The frozen 35M zero-shot signal is modest; any gain from a small assay comes primarily from the adapter.\n"
            "- A DMS-oracle demonstration uses measured database labels as simulated queries; it is not a wet-lab result.\n"
            "- Acquisition-biased labels invalidate split-conformal coverage guarantees; interval calibration uses a single variance-inflation scalar fitted on dev data and reported on held-out data.\n"
            "- The frozen ESM-2 model inherits the repository's pre-training exposure caveat.\n"
            "- All repository limitations remain applicable. Predictions are computational hypotheses, not experimental findings."
        )
