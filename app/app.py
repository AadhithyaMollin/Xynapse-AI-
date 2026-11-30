"""Single Streamlit dashboard for Xynapse AI mutation analyses."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from itertools import combinations
from pathlib import Path
from typing import Any, cast

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit.components.v1 import html as st_html

ROOT = Path(os.environ.get("XYNAPSE_PROJECT_ROOT", Path(__file__).resolve().parents[1])).expanduser()
SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from xynapse.combinatorial import design_non_clashing_combo, extract_ca_coordinates

LOGGER = logging.getLogger(__name__)
DISCLAIMER = "Predictions are computational hypotheses, not experimental findings."
ALPHAFOLD_HOST = "alphafold.ebi.ac.uk"
BIO2_RELEASE = Path("releases/BIO2_PTEN_v1")
BIO2_PREDICTIONS = "PTEN_BIO2_mechanism_extension_confidence_corrected.parquet"
PROTEIN_REGISTRY_CONFIG = Path("configs/protein_registry.json")
PROTEIN_RESULT_STATUSES = {"available", "quarantined", "unreviewed"}
REQUIRED_COLUMNS = {
    "protein_id", "position", "wt", "mut", "ddg_pred", "p_impact", "rank_class",
    "mechanism_flags", "evidence_text", "tier", "esm_model",
}
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
BIO1_TABLES = {
    "Assay performance": "BIO1_PTEN_model_performance.csv",
    "Assay label-direction audit": "BIO1_PTEN_label_direction_validation.csv",
    "Functional-site overlap": "BIO1_functional_site_overlap.csv",
    "Mechanism engine summary": "BIO1_mechanism_engine_v1_summary.csv",
    "Mechanism engine tests": "BIO1_mechanism_engine_v1_tests.csv",
    "Model disagreement by region": "BIO1_model_disagreement_by_region.csv",
    "BIO-1 validation tests": "BIO1_validation_tests.csv",
    "Mechanism evidence rules": "mechanism_evidence_rules.csv",
    "Selected biological case studies": "selected_biological_case_studies.csv",
    "Literature evidence index": "case_study_literature_evidence.csv",
}
REPORTS = {
    "BIO-1 final report": Path("reports/BIO1_FINAL_REPORT.md"),
    "BIO-1 progress": Path("reports/BIO1_PROGRESS.md"),
    "BIO-2 PTEN interpretation": BIO2_RELEASE / "PTEN_Xynapse_Mutation_Interpretation_Report.md",
    "PTEN case study": Path("reports/case_studies/PTEN_P60484_case_study.md"),
    "TP53 case study": Path("reports/case_studies/TP53_P04637_case_study.md"),
}


class ProteinDataLoadError(ValueError):
    """A protein-specific prediction file is absent, unreadable, or invalid."""


def _configured_files(project_root: Path, paths: list[str], patterns: list[str]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for relative in paths:
        candidate = project_root / relative
        if candidate.is_file() and candidate.resolve() not in seen:
            found.append(candidate)
            seen.add(candidate.resolve())
    for pattern in patterns:
        for candidate in sorted(project_root.glob(pattern)):
            if candidate.is_file() and candidate.resolve() not in seen:
                found.append(candidate)
                seen.add(candidate.resolve())
    return found


def discover_protein_registry(project_root: Path = ROOT) -> dict[str, dict[str, Any]]:
    """Discover protein rows from configured prediction tables and retain declared missing proteins."""
    config_path = project_root / PROTEIN_REGISTRY_CONFIG
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        declared = config["proteins"]
        if not isinstance(declared, dict):
            raise ValueError("'proteins' must be an object keyed by protein_id")
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ProteinDataLoadError(f"Cannot read protein registry {config_path}: {exc}") from exc

    records: dict[str, dict[str, Any]] = {}
    for protein_id, details in declared.items():
        if not isinstance(details, dict):
            raise ProteinDataLoadError(f"Invalid registry entry for {protein_id} in {config_path}")
        status = str(details.get("status", "unreviewed")).casefold()
        if status not in PROTEIN_RESULT_STATUSES:
            raise ProteinDataLoadError(
                f"Invalid result status {status!r} for {protein_id} in {config_path}; "
                f"expected one of {sorted(PROTEIN_RESULT_STATUSES)}"
            )
        aliases = [str(protein_id), *(str(alias) for alias in details.get("aliases", []))]
        records[str(protein_id)] = {
            "id": str(protein_id),
            "display_name": str(details.get("display_name") or protein_id),
            "aliases": list(dict.fromkeys(aliases)),
            "status": status,
            "status_reason": details.get("status_reason"),
            "default": bool(details.get("default", False)),
            "preferred_path": details.get("preferred_path"),
            "data_path": None,
            "metadata": {},
            "error": None,
            "warnings": [],
        }

    custom_path: Path | None = None
    custom_dir = os.environ.get("XYNAPSE_DATA_DIR")
    if custom_dir:
        custom_path = Path(custom_dir).expanduser() / "predictions.parquet"
        if not custom_path.is_file():
            raise ProteinDataLoadError(
                f"XYNAPSE_DATA_DIR points to {custom_path}, but predictions.parquet is missing."
            )

    prediction_paths = ([custom_path] if custom_path else [])
    prediction_paths += _configured_files(
        project_root,
        [
            str(details["preferred_path"])
            for details in declared.values()
            if isinstance(details, dict) and details.get("preferred_path")
        ] + list(config.get("prediction_paths", [])),
        list(config.get("prediction_globs", [])),
    )
    prediction_paths = list(dict.fromkeys(path.resolve() for path in prediction_paths))
    paths_by_protein: dict[str, list[Path]] = {}
    prediction_errors: dict[str, list[str]] = {}
    global_prediction_errors: list[str] = []
    custom_ids: set[str] = set()
    preferred_by_protein = {
        str(protein_id): (project_root / str(details["preferred_path"])).resolve()
        for protein_id, details in declared.items()
        if isinstance(details, dict) and details.get("preferred_path")
    }

    for path in prediction_paths:
        try:
            frame = pd.read_parquet(path)
            if "protein_id" not in frame.columns:
                raise ValueError("missing required column 'protein_id'")
            protein_ids = frame["protein_id"].dropna().astype(str).unique().tolist()
            if not protein_ids:
                raise ValueError("prediction table contains no protein_id values")
        except Exception as exc:
            LOGGER.exception("Could not inspect prediction file %s", path)
            message = f"Could not read prediction file {path}: {exc}"
            stem = path.name.removesuffix("_predictions.parquet")
            affected = [stem] if stem != path.name else [
                protein_id for protein_id, preferred in preferred_by_protein.items() if preferred == path
            ]
            if affected:
                for protein_id in affected:
                    prediction_errors.setdefault(protein_id, []).append(message)
            else:
                global_prediction_errors.append(message)
            continue

        for protein_id in protein_ids:
            paths_by_protein.setdefault(protein_id, []).append(path)
            if custom_path is not None and path == custom_path.resolve():
                custom_ids.add(protein_id)
            records.setdefault(protein_id, {
                "id": protein_id,
                "display_name": protein_id,
                "aliases": [protein_id],
                "default": False,
                "preferred_path": None,
                "data_path": None,
                "metadata": {},
                "error": None,
                "warnings": [],
            })


    metadata_paths = _configured_files(
        project_root,
        list(config.get("metadata_paths", [])),
        list(config.get("metadata_globs", [])),
    )
    metadata_by_id: dict[str, dict[str, Any]] = {}
    metadata_errors: dict[str, list[str]] = {}
    global_metadata_errors: list[str] = []
    for path in metadata_paths:
        try:
            frame = pd.read_parquet(path)
            if "protein_id" not in frame.columns:
                raise ValueError("missing required column 'protein_id'")
        except Exception as exc:
            LOGGER.exception("Could not inspect protein metadata %s", path)
            message = f"Could not read protein metadata {path}: {exc}"
            stem = path.name.removesuffix("_protein_metadata.parquet")
            if stem != path.name:
                metadata_errors.setdefault(stem, []).append(message)
                records.setdefault(stem, {
                    "id": stem, "display_name": stem, "aliases": [stem], "default": False,
                    "preferred_path": None, "data_path": None, "metadata": {}, "error": None,
                    "warnings": [],
                })
            else:
                global_metadata_errors.append(message)
            continue
        for row in frame.to_dict(orient="records"):
            protein_id = str(row.get("protein_id", ""))
            if protein_id:
                metadata_by_id[protein_id] = row
                records.setdefault(protein_id, {
                    "id": protein_id, "display_name": protein_id, "aliases": [protein_id],
                    "default": False, "preferred_path": None, "data_path": None,
                    "metadata": {}, "error": None, "warnings": [],
                })

    for protein_id, record in records.items():
        record.setdefault("status", "unreviewed")
        record.setdefault(
            "status_reason",
            "No provenance review is recorded for this protein in configs/protein_registry.json.",
        )
        metadata = metadata_by_id.get(protein_id, {})
        if not metadata and metadata_by_id:
            metadata = next((
                row for row in metadata_by_id.values()
                if str(row.get("uniprot_id") or "") == protein_id
            ), {})
        record["metadata"] = metadata
        aliases = list(record["aliases"])
        uniprot_id = metadata.get("uniprot_id")
        if uniprot_id is not None and pd.notna(uniprot_id):
            aliases.append(str(uniprot_id))
        record["aliases"] = list(dict.fromkeys(aliases))
        record["warnings"].extend(metadata_errors.get(protein_id, []))
        record["warnings"].extend(global_metadata_errors)

        candidates = paths_by_protein.get(protein_id, [])
        preferred = preferred_by_protein.get(protein_id)
        if custom_path is not None:
            if protein_id in custom_ids:
                record["data_path"] = custom_path.resolve()
            else:
                record["error"] = f"The selected XYNAPSE_DATA_DIR table does not contain {protein_id}."
                LOGGER.error("%s (%s): %s", record["display_name"], protein_id, record["error"])
        elif preferred is not None and preferred in candidates:
            record["data_path"] = preferred
        elif candidates:
            record["data_path"] = candidates[0]
            if preferred is not None:
                record["warnings"].append(
                    f"Preferred data file {preferred} is unavailable; using the matching real prediction file."
                )
        else:
            problems = prediction_errors.get(protein_id, []) + global_prediction_errors
            expected = f" Expected file: {project_root / str(record['preferred_path'])}." if record["preferred_path"] else ""
            record["error"] = ("Prediction data is missing or unreadable." + expected + " " + "; ".join(problems)).strip()
            LOGGER.error("%s (%s): %s", record["display_name"], protein_id, record["error"])

    return records


def format_protein_option(value: str, registry: dict[str, dict[str, Any]]) -> str:
    record = registry.get(str(value))
    if record is None:
        return str(value)
    return f"{record['display_name']} · {value}"


def _file_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


@st.cache_data(show_spinner=False)
def load_predictions(
    path: str, protein_id: str | None = None, modified_ns: int | None = None, size_bytes: int | None = None
) -> pd.DataFrame:
    """Cache a table by path, protein, and file signature so refreshed data are not stale."""
    return pd.read_parquet(path)


def _feature_path_for_predictions(path: Path) -> Path | None:
    stem = path.stem
    prefix = stem[:-len("predictions")] if stem.endswith("predictions") else ""
    candidates = [path.parent / f"{prefix}features_tier1.parquet", path.parent / "features_tier1.parquet"]
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def load_prediction_bundle(path: str, protein_id: str | None = None) -> pd.DataFrame:
    """Load prediction rows and join matching generic or protein-prefixed Tier-1 features."""
    prediction_path = Path(path)
    predictions = load_predictions(path, protein_id, *_file_signature(prediction_path))
    feature_path = _feature_path_for_predictions(prediction_path)
    if feature_path is None:
        return predictions
    features = load_predictions(str(feature_path), protein_id, *_file_signature(feature_path))
    keys = [key for key in ("protein_id", "position", "wt", "mut") if key in predictions and key in features]
    if len(keys) != 4:
        raise ValueError(f"Adjacent Tier-1 feature table is missing mutation keys: {feature_path}")
    if predictions.duplicated(keys).any() or features.duplicated(keys).any():
        raise ValueError(f"Prediction and feature tables must have unique mutation keys: {feature_path}")
    additional = [column for column in features.columns if column not in keys and column not in predictions.columns]
    if not additional:
        return predictions
    merged = predictions.merge(
        features[keys + additional], on=keys, how="left", validate="one_to_one", indicator="_feature_join"
    )
    unmatched = int(merged["_feature_join"].eq("left_only").sum())
    if unmatched:
        raise ValueError(f"Tier-1 features do not match {unmatched} prediction rows in {feature_path}")
    return merged.drop(columns="_feature_join")


def load_protein_predictions(protein_id: str, path: Path) -> pd.DataFrame:
    """Load one protein strictly; failures are logged and surfaced as protein-specific errors."""
    try:
        predictions = load_prediction_bundle(str(path), protein_id)
        missing = sorted(REQUIRED_COLUMNS - set(predictions.columns))
        if missing:
            raise ValueError(f"missing required columns: {missing}")
        frame = predictions.loc[predictions["protein_id"].astype(str).eq(protein_id)].copy()
        if frame.empty:
            raise ValueError(f"the file contains no prediction rows for protein_id {protein_id}")
        return frame
    except Exception as exc:
        LOGGER.exception("Failed to load predictions for protein_id=%s from %s", protein_id, path)
        raise ProteinDataLoadError(
            f"{protein_id}: prediction data could not be loaded from {path}: {exc}"
        ) from exc


def load_or_create_accession_predictions(
    project_root: Path, accession: str
) -> tuple[pd.DataFrame, Path, bool]:
    code_root = Path(__file__).resolve().parents[1]
    app_import_path = str(code_root / "app")
    if app_import_path in sys.path:
        sys.path.remove(app_import_path)
    sys.path.insert(0, app_import_path)
    source_import_path = str(code_root / "src")
    if source_import_path not in sys.path:
        sys.path.insert(1, source_import_path)
    from loop_page import LabLoopPageError, _load_accession_predictions

    try:
        _, prediction_path, is_demo = _load_accession_predictions(project_root, accession)
        frame = load_protein_predictions(accession, prediction_path)
    except LabLoopPageError as exc:
        raise ProteinDataLoadError(str(exc)) from exc
    return frame, prediction_path, is_demo


def load_pipeline_summary(prediction_path: Path) -> dict[str, Any] | None:
    summary_path = prediction_path.parent / "pipeline_summary.json"
    if not summary_path.is_file():
        return None
    try:
        value = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        LOGGER.exception("Could not read pipeline summary %s", summary_path)
        raise ValueError(f"Could not read pipeline summary {summary_path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Pipeline summary {summary_path} must contain a JSON object")
    return value


@st.cache_data(show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_markdown(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


def load_thresholds(project_root: Path = ROOT) -> dict[str, float]:
    path = project_root / "reports/model_artifact_bundle.json"
    if not path.is_file():
        raise FileNotFoundError(f"Frozen threshold artifact is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        thresholds = payload["thresholds"]
        values = {
            "ddg_damaging": float(thresholds["ddg_damaging"]),
            "p_impact_high": float(thresholds["p_impact_high"]),
        }
    except (OSError, UnicodeError, KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
        LOGGER.exception("Could not load frozen thresholds from %s", path)
        raise ValueError(f"Could not load frozen thresholds from {path}: {exc}") from exc
    return values


def verify_bio2_release(project_root: Path = ROOT) -> tuple[bool, list[str]]:
    """Check the published BIO-2 release files against their checked-in manifest."""
    release_dir = project_root / BIO2_RELEASE
    manifest_path = release_dir / "BIO2_manifest.json"
    if not manifest_path.is_file():
        return False, ["BIO-2 release manifest is missing"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, [f"Could not read BIO-2 release manifest: {exc}"]

    problems: list[str] = []
    artifacts = manifest.get("artifacts", {})
    for name in (
        BIO2_PREDICTIONS,
        "PTEN_position_level_ranking.csv",
        "PTEN_Xynapse_ranked_mutations.csv",
        "PTEN_Xynapse_Mutation_Interpretation_Report.md",
    ):
        path = release_dir / name
        record = artifacts.get(name)
        if not isinstance(record, dict) or not path.is_file():
            problems.append(f"Missing manifest entry or artifact: {name}")
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != record.get("sha256"):
            problems.append(f"SHA-256 mismatch: {name}")
        if path.stat().st_size != record.get("size_bytes"):
            problems.append(f"File-size mismatch: {name}")
    return not problems, problems


def prediction_counts(frame: pd.DataFrame, thresholds: dict[str, float]) -> dict[str, int]:
    impact = pd.to_numeric(frame["p_impact"], errors="coerce")
    ddg = pd.to_numeric(frame["ddg_pred"], errors="coerce")
    high = impact.ge(thresholds["p_impact_high"]).fillna(False)
    destabilizing = ddg.ge(thresholds["ddg_damaging"]).fillna(False)
    return {
        "mutations": int(len(frame)),
        "positions": int(frame["position"].nunique()),
        "proteins": int(frame["protein_id"].nunique()),
        "high_impact": int(high.sum()),
        "destabilizing": int(destabilizing.sum()),
        "combined": int((high & destabilizing).sum()),
    }


def load_alpha_fold_pdb(accession: str, cache_dir: Path) -> tuple[str | None, str | None]:
    """Fetch and cache an AlphaFold PDB only from the documented host."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    pdb_path = cache_dir / f"{accession}.pdb"
    if pdb_path.is_file():
        return pdb_path.read_text(encoding="utf-8"), None
    if not accession.isalnum() or not accession.isupper():
        return None, "The selected protein identifier is not a supported UniProt accession."
    api_url = f"https://{ALPHAFOLD_HOST}/api/prediction/{urllib.parse.quote(accession)}"
    request = urllib.request.Request(api_url, headers={"User-Agent": "Xynapse-AI/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return None, f"AlphaFold DB could not be reached: {exc}"
    if not isinstance(payload, list):
        return None, "AlphaFold DB returned an unexpected response shape."
    record = next((item for item in payload if isinstance(item, dict)
                   and item.get("uniprotAccession") == accession
                   and item.get("uniprotStart") == 1), None)
    if record is None or not isinstance(record.get("pdbUrl"), str):
        return None, "No full-length AlphaFold PDB record was available for this accession."
    pdb_url = urllib.parse.urlparse(record["pdbUrl"])
    if pdb_url.scheme != "https" or pdb_url.hostname != ALPHAFOLD_HOST:
        return None, "AlphaFold DB returned a structure URL outside the approved host."
    try:
        request = urllib.request.Request(record["pdbUrl"], headers={"User-Agent": "Xynapse-AI/1.0"})
        with urllib.request.urlopen(request, timeout=20) as response:
            size = response.headers.get("Content-Length")
            if size is not None and int(size) > 20 * 1024 * 1024:
                return None, "AlphaFold structure exceeds the dashboard download limit."
            content = response.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, UnicodeDecodeError, ValueError) as exc:
        return None, f"AlphaFold structure download failed: {exc}"
    if not content.startswith("HEADER") and "ATOM  " not in content:
        return None, "AlphaFold DB response did not contain PDB atom records."
    pdb_path.write_text(content, encoding="utf-8")
    return content, None


def color_pdb_by_residue(pdb_text: str, predictions: pd.DataFrame, metric: str) -> tuple[str, float, float]:
    """Set PDB B-factor display values to per-residue means of the selected prediction."""
    residue_means = cast(pd.Series, predictions.groupby("position")[metric].mean())
    residue_values = {int(position): float(value) for position, value in residue_means.items()}
    numeric_values = [float(value) for value in residue_values.values() if pd.notna(value)]
    if not numeric_values:
        raise ValueError(f"No per-residue values are available for {metric}")
    colored_lines = []
    for line in pdb_text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 66:
            try:
                position = int(line[22:26].strip())
            except ValueError:
                colored_lines.append(line)
                continue
            value = residue_values.get(position)
            if value is not None and pd.notna(value):
                line = line[:60] + f"{float(value):6.2f}" + line[66:]
        colored_lines.append(line)
    return "\n".join(colored_lines) + "\n", min(numeric_values), max(numeric_values)


def _render_structure(
    pdb_text: str, frame: pd.DataFrame, metric: str, selected_position: int | None = None
) -> None:
    import py3Dmol

    colored, minimum, maximum = color_pdb_by_residue(pdb_text, frame, metric)
    view = py3Dmol.view(width=900, height=520)
    view.addModel(colored, "pdb")
    if minimum == maximum:
        view.setStyle({"cartoon": {"color": "green"}})
    else:
        view.setStyle({"cartoon": {"colorscheme": {
            "prop": "b", "gradient": "roygb", "min": minimum, "max": maximum,
        }}})
    if selected_position is not None:
        view.addStyle(
            {"resi": int(selected_position)},
            {"stick": {"colorscheme": "greenCarbon"}, "sphere": {"color": "orange", "radius": 1.2}},
        )
    view.zoomTo()
    st_html(view._make_html(), height=540, scrolling=False)
    if metric == "ddg_pred":
        metric_description = "per-residue mean predicted ddG (kcal/mol)"
        low_meaning = "lowest ddG · more stabilizing"
        high_meaning = "highest ddG · more destabilizing"
    elif metric == "p_impact":
        metric_description = "per-residue mean p_impact"
        low_meaning = "lower probability for the damaging class"
        high_meaning = "higher probability for the damaging class"
    else:
        metric_description = f"per-residue mean {metric}"
        low_meaning = f"lowest {metric}"
        high_meaning = f"highest {metric}"
    if minimum == maximum:
        st.caption(
            f"py3Dmol colors each residue by {metric_description}. All residues have the same value: "
            f"{minimum:.3f}; the structure is shown in uniform green."
        )
    else:
        legend_ticks = [
            minimum + (maximum - minimum) * fraction
            for fraction in (0.0, 0.25, 0.5, 0.75, 1.0)
        ]
        tick_labels = "".join(
            f"<span>{color}<br>{value:.3f}</span>"
            for color, value in zip(("Red", "Yellow", "Green", "Cyan", "Blue"), legend_ticks)
        )
        st.markdown(
            f"""<div style="padding:.9rem 1rem;border:1px solid rgba(128,128,128,.25);
                    border-radius:14px;margin-top:.5rem">
              <div><strong>py3Dmol color legend</strong> · {metric_description} ·
                range {minimum:.3f}–{maximum:.3f}</div>
              <div aria-label="ROYGB residue-value color scale"
                   style="height:12px;border-radius:8px;margin:.65rem 0 .35rem;
                          background:linear-gradient(to right,#ff0000,#ffff00,#00ff00,#00ffff,#0000ff)">
              </div>
              <div style="display:flex;justify-content:space-between;gap:.4rem;font-size:.78rem;text-align:center">
                {tick_labels}
              </div>
              <div style="font-size:.82rem;margin-top:.65rem">
                {low_meaning} · {high_meaning}.
              </div>
              <div style="font-size:.82rem;opacity:.8;margin-top:.35rem">
                Green-carbon sticks and the orange sphere mark the selected residue.
              </div>
            </div>""",
            unsafe_allow_html=True,
        )


@st.cache_data(show_spinner=False)
def _heatmap_arrays(
    frame: pd.DataFrame, accession: str, metric: str, position_start: int, position_end: int
) -> tuple[list[int], Any, Any]:
    required = {"position", "wt", "mut", metric}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{accession}: prediction table is missing columns {sorted(missing)}")
    selected = frame.loc[
        frame["position"].between(position_start, position_end) & frame["mut"].ne(frame["wt"])
    ].copy()
    positions = sorted(int(value) for value in selected["position"].dropna().unique())
    values = selected.pivot(index="mut", columns="position", values=metric).reindex(
        index=list(AMINO_ACIDS), columns=positions
    )
    wild_types = selected.pivot(index="mut", columns="position", values="wt").reindex(
        index=list(AMINO_ACIDS), columns=positions
    )
    rank_classes = (
        selected.pivot(index="mut", columns="position", values="rank_class").reindex(
            index=list(AMINO_ACIDS), columns=positions
        )
        if "rank_class" in selected else None
    )
    mutations = pd.DataFrame(index=list(AMINO_ACIDS), columns=positions, dtype=object)
    for position in positions:
        mutations[position] = [
            f"{wild_types.at[mutant, position]}{position}{mutant}"
            if pd.notna(wild_types.at[mutant, position]) else None
            for mutant in AMINO_ACIDS
        ]
    customdata = []
    for mutant in AMINO_ACIDS:
        row = []
        for position in positions:
            wt = wild_types.at[mutant, position]
            rank_class = rank_classes.at[mutant, position] if rank_classes is not None else None
            row.append([
                str(wt) if pd.notna(wt) else None,
                mutations.at[mutant, position],
                str(rank_class) if pd.notna(rank_class) else None,
            ])
        customdata.append(row)
    return positions, values.to_numpy(dtype=float), customdata


def _mutation_heatmap_figure(
    frame: pd.DataFrame,
    metric: str,
    position_range: tuple[int, int],
    accession: str,
) -> go.Figure:
    positions, values, customdata = _heatmap_arrays(
        frame, accession, metric, position_range[0], position_range[1]
    )
    if metric == "ddg_pred":
        colorbar_title = "predicted ddG, kcal/mol; + destabilizing"
        hovertemplate = (
            "position: %{x}<br>mutation: %{customdata[1]}<br>wt: %{customdata[0]}"
            "<br>ddg_pred: %{z:.3f}<extra></extra>"
        )
        colors = "RdBu_r"
        limits: dict[str, Any] = {"zmid": 0}
    elif metric == "p_impact":
        colorbar_title = "p_impact (0 to 1)"
        hovertemplate = (
            "position: %{x}<br>mutation: %{customdata[1]}<br>wt: %{customdata[0]}"
            "<br>p_impact: %{z:.3f}"
        )
        if "rank_class" in frame:
            hovertemplate += "<br>rank_class: %{customdata[2]}"
        hovertemplate += "<extra></extra>"
        colors = "Viridis"
        limits = {"zmin": 0, "zmax": 1}
    else:
        colorbar_title = metric
        hovertemplate = (
            "position: %{x}<br>mutation: %{customdata[1]}<br>wt: %{customdata[0]}"
            f"<br>{metric}: %{{z:.3f}}<extra></extra>"
        )
        colors = "RdBu_r"
        limits = {"zmid": 0}
    figure = go.Figure(go.Heatmap(
        x=positions,
        y=list(AMINO_ACIDS),
        z=values,
        customdata=customdata,
        colorscale=colors,
        colorbar={"title": colorbar_title},
        hovertemplate=hovertemplate,
        **limits,
    ))
    figure.update_layout(
        title=f"{accession} · {metric}",
        xaxis_title="Position (1-based)",
        yaxis_title="Mutant amino acid",
        height=640,
        margin=dict(l=8, r=8, t=48, b=8),
    )
    return figure


def _render_overview(frame: pd.DataFrame, protein_id: str, protein_name: str, source_label: str,
                     thresholds: dict[str, float], pipeline_summary: dict[str, Any] | None,
                     protein_metadata: dict[str, Any]) -> None:
    counts = prediction_counts(frame, thresholds)
    sequence = protein_metadata.get("sequence")
    sequence_length = protein_metadata.get("length")
    if isinstance(sequence, str) and sequence:
        sequence_length = len(sequence)
    if sequence_length is None and pipeline_summary and pipeline_summary.get("protein_id") == protein_id:
        sequence_length = pipeline_summary.get("sequence_length")
    unique_mutations = int(frame[["position", "wt", "mut"]].drop_duplicates().shape[0])
    st.subheader(f"{protein_name} · {protein_id}")
    st.caption(f"**Prediction table:** {source_label}")
    profile_columns = st.columns(5)
    profile_values = [
        ("UniProt accession", str(protein_metadata.get("uniprot_id") or protein_id)),
        ("Reference length", f"{sequence_length:,} aa" if sequence_length else "Not supplied"),
        ("Positions represented", f"{counts['positions']:,}"),
        ("Mutation records", f"{counts['mutations']:,}"),
        ("Unique substitutions", f"{unique_mutations:,}"),
    ]
    for column, (label, value) in zip(profile_columns, profile_values):
        column.metric(label, value)
    with st.expander("Protein record and provenance", expanded=False):
        if protein_metadata:
            display_metadata = {str(key): str(value) for key, value in protein_metadata.items() if key != "sequence"}
            st.json(display_metadata)
            if isinstance(sequence, str) and sequence:
                st.caption("Sequence from the locally available protein metadata table.")
                st.code(sequence, language=None)
        else:
            st.caption("No protein metadata record is available. Prediction rows and their source table remain visible above.")
        if pipeline_summary:
            st.markdown("**Pipeline run summary**")
            st.json(pipeline_summary)
    columns = st.columns(6)
    metrics = [
        ("Substitutions", f"{counts['mutations']:,}"),
        ("Proteins in selected rows", f"{counts['proteins']:,}"),
        ("Residues covered", f"{counts['positions']:,}"),
        ("High-impact signals", f"{counts['high_impact']:,}"),
        ("Destabilizing signals", f"{counts['destabilizing']:,}"),
        ("Both thresholds", f"{counts['combined']:,}"),
    ]
    for column, (label, value) in zip(columns, metrics):
        column.metric(label, value)
    st.caption(
        f"Thresholds shown are frozen project rules: impact ≥ {thresholds['p_impact_high']:.6f}; "
        f"positive destabilizing ΔΔG ≥ {thresholds['ddg_damaging']:.6f} kcal/mol. "
        "Counts are prioritization signals, not clinical classifications."
    )

    left, right = st.columns((1.05, 1.4))
    with left:
        class_counts = frame["rank_class"].fillna("unclassified").astype(str).value_counts().rename_axis("Class").reset_index(name="Variants")
        fig = px.bar(class_counts, x="Class", y="Variants", color="Class", title="Prediction class distribution")
        fig.update_layout(showlegend=False, margin=dict(l=8, r=8, t=45, b=8))
        st.plotly_chart(fig, width="stretch")
    with right:
        plot = frame.copy()
        plot["Mutation"] = plot["wt"].astype(str) + plot["position"].astype(str) + plot["mut"].astype(str)
        color = "rank_class" if "rank_class" in plot else None
        hover = [column for column in ("Mutation", "mechanism_flags", "bio2_context", "bio2_mechanism_hypotheses") if column in plot]
        fig = px.scatter(
            plot, x="ddg_pred", y="p_impact", color=color, hover_name="Mutation",
            hover_data=hover, title="Impact probability vs. predicted stability change",
            labels={"ddg_pred": "Predicted ΔΔG (kcal/mol; positive = destabilizing)", "p_impact": "Function-impact probability"},
            opacity=0.62,
        )
        fig.add_hline(y=thresholds["p_impact_high"], line_dash="dash", line_color="#b45309")
        fig.add_vline(x=thresholds["ddg_damaging"], line_dash="dash", line_color="#b45309")
        fig.update_layout(margin=dict(l=8, r=8, t=45, b=8))
        st.plotly_chart(fig, width="stretch")

def _render_mutation_explorer(frame: pd.DataFrame, protein_id: str, project_root: Path,
                              thresholds: dict[str, float]) -> None:
    st.subheader(f"Mutation explorer · {protein_id}")
    st.caption("Filter by residue, prediction class, and evidence; download the filtered rows for review.")
    classes = sorted(frame["rank_class"].dropna().astype(str).unique())
    class_filter = st.multiselect("Prediction class", classes, default=[], key="explorer_class")
    low, high = int(frame["position"].min()), int(frame["position"].max())
    if low < high:
        position_range = st.slider("Residue range", min_value=low, max_value=high, value=(low, high), key="explorer_positions")
    else:
        position_range = (low, high)
        st.caption(f"This dataset contains one represented residue: {low}.")
    minimum_impact = st.slider("Minimum function-impact probability", 0.0, 1.0, 0.0, 0.01, key="explorer_impact")

    filtered = frame.loc[frame["position"].between(position_range[0], position_range[1])].copy()
    if class_filter:
        filtered = filtered.loc[filtered["rank_class"].astype(str).isin(class_filter)]
    filtered = filtered.loc[pd.to_numeric(filtered["p_impact"], errors="coerce").ge(minimum_impact)]
    st.caption(f"Showing **{len(filtered):,}** of **{len(frame):,}** substitutions for {protein_id}.")

    preferred = [
        "position", "wt", "mut", "ddg_pred", "p_impact", "rank_class",
        "mechanism_flags", "bio2_context", "bio2_mechanism_hypotheses", "bio2_evidence_quality",
        "domain_annotations", "region_annotations", "motif_annotations", "plddt", "rsasa",
        "n_contacts_8A", "n_eff", "evidence_text",
    ]
    shown = [column for column in preferred if column in filtered]
    show_all_columns = st.checkbox("Show every available protein, mutation, feature, and evidence field", value=False, key="show_all_fields")
    visible = filtered.drop(columns=["confidence", "ddg_confidence"], errors="ignore")
    st.dataframe(visible if show_all_columns else visible[shown], width="stretch", hide_index=True)
    st.caption(f"Displaying {len(visible.columns) if show_all_columns else len(shown)} of {len(visible.columns)} available columns.")
    st.download_button(
        "Download filtered mutations with available fields (CSV)", data=csv_bytes(visible),
        file_name=f"{protein_id}_filtered_mutations.csv", mime="text/csv", key="mutation_csv",
    )

    heatmap_metrics = [column for column in ("ddg_pred", "p_impact", "esm_llr") if column in frame]
    if heatmap_metrics:
        metric = st.selectbox("Heatmap metric", heatmap_metrics, key="explorer_heatmap_metric")
        fig = _mutation_heatmap_figure(frame, metric, (low, high), protein_id)
        st.plotly_chart(fig, width="stretch")

    if st.checkbox(
        "Load 3D view from py3Dmol",
        help="Fetches the AlphaFold structure over the network.",
        value=False,
    ):
        pdb_text, error = load_alpha_fold_pdb(protein_id, project_root / "data/raw/alphafold")
        if error:
            st.caption(error)
        elif pdb_text:
            structure_metric = st.selectbox(
                "Color structure by per-residue mean", [column for column in ("p_impact", "ddg_pred", "esm_llr") if column in frame],
                key="structure_metric",
            )
            _render_structure(pdb_text, frame, structure_metric)


@st.cache_data(show_spinner=False)
def _cached_ca_coordinates(pdb_source: str) -> dict[int, Any]:
    return extract_ca_coordinates(pdb_source)


def _local_structure_path(
    project_root: Path, protein_id: str, accession: str | None = None
) -> Path | None:
    identifiers = list(dict.fromkeys((accession or protein_id, protein_id)))
    candidates: list[Path] = []
    for identifier in identifiers:
        candidates.extend((
            project_root / "demo_data/structures" / f"{identifier}.pdb",
            project_root / "data/raw/alphafold" / f"{identifier}.pdb",
            project_root / "data/raw/alphafold" / f"AF-{identifier}-F1-model_v4.pdb",
            project_root / "data/raw/alphafold" / f"AF-{identifier}-F1-model_v6.pdb",
        ))
    if protein_id in {"TP63", "TP73"}:
        candidates.append(
            project_root / "TP63_TP73_RELEASE" / "relaxed" / f"{protein_id}_prepared.pdb"
        )
    candidates.extend(Path("/tmp") / f"{identifier}.pdb" for identifier in identifiers)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _render_combinatorial_designer(
    frame: pd.DataFrame,
    protein_id: str,
    project_root: Path,
    accession: str | None = None,
    local_structure_id: str | None = None,
) -> None:
    st.subheader("3D Epistatic Multi-Mutant Designer (Non-Clashing Combinatorial Stack)")
    st.caption(
        "Computational additivity hypothesis (assuming independent, non-interacting sites): greedily "
        "stacks stabilizing single-point candidates "
        "separated by a minimum 3D Cα–Cα distance to avoid local steric clashes and short-range "
        "negative epistasis. Outputs are unvalidated computational hypotheses, not experimental measurements."
    )

    left, right = st.columns(2)
    with left:
        k_muts = st.slider(
            "Target mutations to stack", min_value=2, max_value=5, value=3, step=1,
        )
        min_dist = st.slider(
            "Minimum 3D Cα–Cα separation (Å)", min_value=6.0, max_value=15.0, value=8.0, step=0.5,
        )
    with right:
        max_p_impact = st.slider(
            "Max p_impact cutoff (frozen high-impact threshold = 0.587)",
            min_value=0.10, max_value=1.00, value=0.587, step=0.01,
        )
        require_stabilizing = st.checkbox(
            "Require predicted stabilizing ΔΔG (< 0 kcal/mol)", value=True,
        )

    structure_accession = accession or protein_id
    pdb_path = _local_structure_path(
        project_root, local_structure_id or protein_id, structure_accession
    )
    pdb_text: str | None = None
    ca_coords: dict[int, Any] = {}
    if pdb_path is not None:
        try:
            pdb_text = pdb_path.read_text(encoding="utf-8")
            ca_coords = _cached_ca_coordinates(str(pdb_path))
        except (OSError, UnicodeError) as exc:
            LOGGER.warning("Could not read cached PDB structure %s: %s", pdb_path, exc)

    if not ca_coords:
        try:
            pdb_text, structure_error = load_alpha_fold_pdb(structure_accession, Path("/tmp"))
        except (OSError, UnicodeError, ValueError) as exc:
            LOGGER.warning("Could not cache AlphaFold structure for %s: %s", structure_accession, exc)
            structure_error = str(exc)
        if pdb_text:
            ca_coords = _cached_ca_coordinates(pdb_text)
        if not ca_coords:
            st.info(
                structure_error
                or "No cached 3D PDB structure is available for this protein to compute spatial Cα distances."
            )
            return

    selected_df, summary = design_non_clashing_combo(
        frame,
        ca_coords,
        k_muts=k_muts,
        min_dist_angstrom=min_dist,
        max_p_impact=max_p_impact,
        require_stabilizing=require_stabilizing,
    )
    if selected_df.empty:
        st.warning(
            "No candidate mutations satisfied the current ΔΔG, p_impact, and 3D separation filters. "
            "Try relaxing the sliders."
        )
        return

    metrics = st.columns(4)
    metrics[0].metric("Stacked Design", " / ".join(selected_df["variant"]))
    metrics[1].metric(
        "Additive ΔΔG Hypothesis", f"{summary['additive_ddg_kcal_mol']:+.2f} kcal/mol",
    )
    metrics[2].metric(
        "Joint Low-Impact Score (Indep. Approx.)",
        f"{summary['joint_low_impact_prob']:.1%}",
    )
    metrics[3].metric(
        "Min Pairwise Cα Separation",
        f"{summary['min_pairwise_distance_angstrom']:.1f} Å",
    )

    display_columns = [
        "variant", "position", "wt", "mut", "ddg_pred", "p_impact",
        "rank_class", "min_neighbor_dist_angstrom",
    ]
    display_table = selected_df[display_columns].rename(columns={
        "variant": "Variant (computational additivity hypothesis)",
        "position": "Position",
        "wt": "Wild type",
        "mut": "Substitution",
        "ddg_pred": "Predicted ΔΔG (kcal/mol)",
        "p_impact": "p_impact",
        "rank_class": "Prediction class",
        "min_neighbor_dist_angstrom": "Min neighbor Cα distance (Å)",
    })
    st.dataframe(display_table, use_container_width=True, hide_index=True)
    export_table = display_table.copy()
    export_table["hypothesis_note"] = "Computational additivity hypothesis; not experimentally measured"
    export_table["assumption_note"] = "Assumes independent, non-interacting sites"
    st.download_button(
        "Export Combinatorial Design Hypothesis (CSV)",
        data=csv_bytes(export_table),
        file_name=f"{protein_id}_combinatorial_additivity_hypothesis.csv",
        mime="text/csv",
        key="combinatorial_design_csv",
    )

    import py3Dmol

    view = py3Dmol.view(width=900, height=520)
    view.addModel(pdb_text, "pdb")
    view.setStyle({"cartoon": {"color": "lightgray", "opacity": 0.75}})
    selected_positions = [int(position) for position in selected_df["position"]]
    for row in selected_df.itertuples(index=False):
        position = int(row.position)
        coord = ca_coords[position]
        view.addStyle(
            {"resi": position},
            {"stick": {"color": "#00cc66", "radius": 0.35}},
        )
        view.addLabel(
            f"{row.wt}{position}{row.mut}",
            {
                "position": {"x": float(coord[0]), "y": float(coord[1]), "z": float(coord[2])},
                "backgroundColor": "#00cc66",
                "fontColor": "white",
                "fontSize": 14,
                "borderThickness": 1,
            },
        )
    for left_position, right_position in combinations(selected_positions, 2):
        left_coord = ca_coords[left_position]
        right_coord = ca_coords[right_position]
        distance = math.dist(left_coord, right_coord)
        start = {"x": float(left_coord[0]), "y": float(left_coord[1]), "z": float(left_coord[2])}
        end = {"x": float(right_coord[0]), "y": float(right_coord[1]), "z": float(right_coord[2])}
        view.addCylinder({
            "start": start, "end": end, "radius": 0.08, "color": "cyan",
            "fromCap": 0, "toCap": 0, "dashed": True,
        })
        midpoint = {
            axis: (start[axis] + end[axis]) / 2.0
            for axis in ("x", "y", "z")
        }
        view.addLabel(
            f"{distance:.1f} Å",
            {
                "position": midpoint,
                "backgroundColor": "cyan",
                "fontColor": "black",
                "fontSize": 12,
            },
        )
    view.zoomTo({"resi": selected_positions})
    st_html(view._make_html(), height=540, scrolling=False)


def _render_bio2(project_root: Path, thresholds: dict[str, float],
                 release_integrity: tuple[bool, list[str]] | None = None) -> None:
    st.subheader("BIO-2 · PTEN integrated mutation analysis")
    st.caption("7,657 single-substitution hypotheses with structural, evolutionary, domain, region, and mechanism context.")
    release_dir = project_root / BIO2_RELEASE
    prediction_path = release_dir / BIO2_PREDICTIONS
    if not prediction_path.is_file():
        st.caption("The BIO-2 PTEN release table is not present in this checkout.")
        return

    manifest_ok, problems = release_integrity or verify_bio2_release(project_root)
    if manifest_ok:
        st.success("BIO-2 release files match the checked-in SHA-256 and size manifest.")
    else:
        st.error("BIO-2 release integrity check failed: " + "; ".join(problems))

    bio2 = load_prediction_bundle(str(prediction_path), "P60484")
    counts = prediction_counts(bio2, thresholds)
    metrics = st.columns(5)
    for column, (label, value) in zip(metrics, [
        ("Mutations", counts["mutations"]),
        ("High impact", counts["high_impact"]),
        ("Destabilizing", counts["destabilizing"]),
        ("Both thresholds", counts["combined"]),
        ("Residues", counts["positions"]),
    ]):
        column.metric(label, f"{value:,}")

    left, right = st.columns(2)
    if "bio2_context" in bio2:
        contexts = bio2["bio2_context"].fillna("Unannotated").astype(str).value_counts().head(12).rename_axis("Context").reset_index(name="Mutations")
        with left:
            st.plotly_chart(px.bar(contexts, x="Mutations", y="Context", orientation="h", title="Mutation coverage by biological context"), width="stretch")
    if "bio2_mechanism_hypotheses" in bio2:
        mechanisms = (bio2["bio2_mechanism_hypotheses"].fillna("").astype(str).str.split(";").explode().str.strip())
        mechanisms = mechanisms[mechanisms.ne("")].value_counts().head(12).rename_axis("Evidence-based hypothesis").reset_index(name="Mutations")
        with right:
            if not mechanisms.empty:
                st.plotly_chart(px.bar(mechanisms, x="Mutations", y="Evidence-based hypothesis", orientation="h", title="Evidence-based mechanism hypotheses"), width="stretch")

    ranked_path = release_dir / "PTEN_Xynapse_ranked_mutations.csv"
    if ranked_path.is_file():
        ranked = load_csv(str(ranked_path))
        st.markdown("#### Highest-priority candidates")
        st.caption("Exploratory ordering only: combined threshold flags and report-priority score are not clinical classifications.")
        top = ranked.sort_values("report_priority_score", ascending=False).head(25) if "report_priority_score" in ranked else ranked.head(25)
        candidate_columns = [column for column in (
            "position", "wt", "mut", "ddg_pred", "p_impact", "rank_class", "report_priority_score",
            "bio2_context", "bio2_mechanism_hypotheses", "bio2_evidence_quality", "bio2_mechanism_evidence",
        ) if column in top]
        st.dataframe(top[candidate_columns], width="stretch", hide_index=True)
        st.download_button(
            "Download all 7,657 ranked PTEN substitutions (CSV)", data=csv_bytes(ranked),
            file_name="PTEN_BIO2_ranked_mutations.csv", mime="text/csv", key="bio2_ranked_csv",
        )

    position_path = release_dir / "PTEN_position_level_ranking.csv"
    if position_path.is_file():
        positions = load_csv(str(position_path))
        st.markdown("#### Position-level view")
        if {"mean_impact", "mean_ddg", "position"}.issubset(positions.columns):
            fig = px.scatter(
                positions, x="position", y="mean_impact", color="mean_ddg", size="high_impact_substitutions",
                hover_data=[column for column in ("wt", "domain_annotations", "plddt", "contacts", "structural_support") if column in positions],
                title="Residue-level average impact and stability signals",
                labels={"position": "PTEN residue", "mean_impact": "Mean function-impact probability", "mean_ddg": "Mean predicted ΔΔG"},
            )
            st.plotly_chart(fig, width="stretch")
        st.dataframe(positions.head(50), width="stretch", hide_index=True)
        st.download_button(
            "Download all residue-level rankings (CSV)", data=csv_bytes(positions),
            file_name="PTEN_position_level_ranking.csv", mime="text/csv", key="bio2_positions_csv",
        )

    st.markdown("#### Integrated evidence table")
    st.caption("Use the Mutation explorer tab for filters; download the complete release table below.")
    st.download_button(
        "Download complete BIO-2 release table (CSV)",
        data=csv_bytes(bio2.drop(columns=["confidence", "ddg_confidence"], errors="ignore")),
        file_name="PTEN_BIO2_release.csv", mime="text/csv", key="bio2_full_csv",
    )
    report_path = release_dir / "PTEN_Xynapse_Mutation_Interpretation_Report.md"
    if report_path.is_file():
        with st.expander("Read the complete BIO-2 interpretation report", expanded=False):
            st.markdown(load_markdown(str(report_path)))


def _render_bio1(project_root: Path) -> None:
    st.subheader("BIO-1 · assay review and biological evidence")

    performance_path = project_root / "reports" / BIO1_TABLES["Assay performance"]
    if performance_path.is_file():
        performance = load_csv(str(performance_path))
        total = int(performance["Total_variants"].sum()) if "Total_variants" in performance else 0
        c1, c2, c3 = st.columns(3)
        c1.metric("PTEN assay rows reviewed", f"{total:,}")
        c2.metric("Assays", f"{len(performance):,}")
        if "AUROC" in performance:
            c3.metric("Mean assay AUROC", f"{performance['AUROC'].mean():.3f}")
        st.markdown("#### Assay-level model metrics")
        if "AUROC" in performance:
            plot = performance.melt(id_vars="Assay", value_vars=[column for column in ("AUROC", "AUPRC", "Balanced_accuracy") if column in performance], var_name="Metric", value_name="Score")
            st.plotly_chart(px.bar(plot, x="Assay", y="Score", color="Metric", barmode="group", title="Performance differs by PTEN assay"), width="stretch")
        st.dataframe(performance, width="stretch", hide_index=True)

    for title, filename in BIO1_TABLES.items():
        path = project_root / "reports" / filename
        if title == "Assay performance" or not path.is_file():
            continue
        with st.expander(title, expanded=title in {"Assay label-direction audit", "Functional-site overlap"}):
            table = load_csv(str(path))
            st.dataframe(table, width="stretch", hide_index=True)
            st.download_button(
                f"Download {title} CSV", data=csv_bytes(table), file_name=filename,
                mime="text/csv", key=f"bio1_{filename}",
            )


def _render_reports(project_root: Path) -> None:
    st.subheader("Reports and methods")
    available = {label: project_root / path for label, path in REPORTS.items() if (project_root / path).is_file()}
    if not available:
        st.info("No report files are present in this checkout.")
        return
    selected = st.selectbox("Open report", list(available), key="report_selector")
    report_path = available[selected]
    text = load_markdown(str(report_path))
    st.markdown(text)
    st.download_button(
        "Download this report", data=text.encode("utf-8"), file_name=report_path.name,
        mime="text/markdown", key="report_download",
    )

    manifest_path = project_root / BIO2_RELEASE / "BIO2_manifest.json"
    if manifest_path.is_file():
        with st.expander("BIO-2 release manifest and checksums"):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            st.json(manifest)


def _apply_app_styles() -> None:
    st.markdown(
        """<style>
        .block-container {max-width: 1440px; padding-top: 2rem; padding-bottom: 3.5rem;}
        .xynapse-hero {padding: 2rem 2.2rem; border-radius: 24px; margin: .4rem 0 1.6rem;
                       background: linear-gradient(125deg, rgba(13,148,136,.20), rgba(59,130,246,.13));
                       border: 1px solid rgba(128,128,128,.25);}
        .xynapse-kicker {text-transform: uppercase; letter-spacing: .16em; font-size: .72rem;
                         font-weight: 700; opacity: .74; margin-bottom: .65rem;}
        .xynapse-hero h1 {margin: 0; font-size: clamp(2rem, 4vw, 3.1rem); letter-spacing: -.035em;}
        .xynapse-hero p {margin: .75rem 0 0; max-width: 70ch; opacity: .84; font-size: 1.03rem;}
        div[data-testid="stMetric"] {padding: 1rem 1.1rem; border: 1px solid rgba(128,128,128,.22);
                                     border-radius: 16px; background: rgba(128,128,128,.045);}
        div[data-testid="stForm"] {padding: 1.25rem; border: 1px solid rgba(128,128,128,.22);
                                  border-radius: 18px; background: rgba(128,128,128,.035);}
        div[data-testid="stTextInput"] input {min-height: 3rem; border-radius: 12px;}
        div.stButton > button[kind="primary"] {border-radius: 12px; min-height: 3rem; font-weight: 650;}
        div[data-testid="stTabs"] button {font-weight: 600;}
        </style>""",
        unsafe_allow_html=True,
    )


def _render_prediction_workspace(start_page: Any) -> None:
    _apply_app_styles()
    selected_accession = str(st.session_state.get("selected_protein", "")).strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{6,10}", selected_accession):
        st.info("Choose a UniProt accession to open its prediction workspace.")
        st.page_link(start_page, label="Choose a protein")
        return
    protein_id = selected_accession

    try:
        protein_registry = discover_protein_registry(ROOT)
    except ProteinDataLoadError as exc:
        LOGGER.exception("Could not build the dashboard protein registry")
        st.error(str(exc))
        return
    if not protein_registry:
        st.error(f"No protein records are configured or discoverable under {ROOT}.")
        return

    protein_record = protein_registry.get(protein_id)
    matching_alias = None
    if protein_record is None:
        try:
            frame, source_path, is_demo = load_or_create_accession_predictions(ROOT, protein_id)
        except ProteinDataLoadError as exc:
            st.error(str(exc))
            st.page_link(start_page, label="Enter a different accession")
            return
        matching_alias = next(
            (record for record in protein_registry.values() if protein_id in record["aliases"]),
            None,
        )
        protein_name = matching_alias["display_name"] if matching_alias else protein_id
        protein_metadata = {}
        if is_demo:
            st.caption("DEMO - NOT REAL")
        else:
            st.caption(f"Pipeline predictions loaded for UniProt accession {selected_accession}.")
    else:
        protein_name = protein_record["display_name"]
        if protein_record["error"]:
            st.error(f"{protein_name} ({protein_id}): {protein_record['error']}")
            return
        if protein_record["status"] != "available":
            reason = protein_record.get("status_reason") or "This protein is not approved for result views."
            message = (
                f"{protein_name} ({protein_id}) results are unavailable: "
                f"status is {protein_record['status']}. {reason}"
            )
            LOGGER.warning(message)
            st.error(message)
            return

        source_path = protein_record["data_path"]
        if not isinstance(source_path, Path):
            message = f"{protein_name} ({protein_id}): no prediction data path is registered."
            LOGGER.error(message)
            st.error(message)
            return
        try:
            frame = load_protein_predictions(protein_id, source_path)
        except ProteinDataLoadError as exc:
            st.error(str(exc))
            return
        protein_metadata = protein_record["metadata"]
    try:
        thresholds = load_thresholds(ROOT)
    except (OSError, ValueError) as exc:
        LOGGER.exception("Could not load dashboard thresholds")
        st.error(f"Could not load the frozen project thresholds: {exc}")
        return

    bio2_integrity = verify_bio2_release(ROOT)
    model_names = sorted(frame["esm_model"].dropna().astype(str).unique())
    tiers = sorted(frame["tier"].dropna().astype(str).unique())
    st.sidebar.markdown("#### Active protein")
    st.sidebar.caption(f"{protein_name} · {protein_id}")
    st.sidebar.caption(f"{len(frame):,} substitutions · {', '.join(tiers)} · {', '.join(model_names)}")
    st.sidebar.page_link(start_page, label="Change protein")

    if source_path.resolve() == (ROOT / BIO2_RELEASE / BIO2_PREDICTIONS).resolve():
        valid, problems = bio2_integrity
        if valid:
            st.sidebar.caption("BIO-2 release checksums: verified")
        else:
            LOGGER.error("BIO-2 release integrity check failed: %s", "; ".join(problems))
            st.sidebar.caption("BIO-2 release checksum verification failed.")

    try:
        pipeline_summary = load_pipeline_summary(source_path)
    except ValueError as exc:
        st.caption(f"{protein_name} pipeline summary is unavailable: {exc}")
        pipeline_summary = None
    st.markdown(
        f"""<div class="xynapse-hero"><div class="xynapse-kicker">Prediction workspace</div>
        <h1>{protein_name}</h1><p>UniProt accession <strong>{selected_accession}</strong> · mutation predictions,
        structural context, and supporting evidence.</p></div>""",
        unsafe_allow_html=True,
    )
    overview_tab, explorer_tab, bio2_tab, bio1_tab, reports_tab, combinatorial_tab = st.tabs([
        "Overview", "Mutation explorer", "BIO-2 · PTEN", "BIO-1 · Evidence", "Reports & methods",
        "3D Multi-Mutant Designer",
    ])
    with overview_tab:
        _render_overview(
            frame, protein_id, protein_name, source_path.as_posix(), thresholds, pipeline_summary, protein_metadata
        )
        st.markdown("#### What this workspace includes")
        status_cols = st.columns(3)
        status_cols[0].info("**Variant predictions**\n\nStability ΔΔG, function-impact probability, classes, and mechanism hints.")
        status_cols[1].info("**Biological context**\n\nBIO-2 structural, evolutionary, domain, region, and evidence-rule annotations for PTEN.")
        status_cols[2].info("**Audit trail**\n\nBIO-1 assay direction, performance, functional-site overlap, validation tables, and reports.")

    with explorer_tab:
        _render_mutation_explorer(frame, protein_id, ROOT, thresholds)

    with bio2_tab:
        if protein_id != "P60484":
            st.caption("BIO-2 evidence in this release is PTEN-specific.")
        _render_bio2(ROOT, thresholds, bio2_integrity)

    with bio1_tab:
        if protein_id != "P60484":
            st.caption("BIO-1 evidence tables in this release are PTEN-specific.")
        _render_bio1(ROOT)

    with reports_tab:
        _render_reports(ROOT)

    with combinatorial_tab:
        structure_id = (
            protein_record["id"] if protein_record is not None
            else matching_alias["id"] if matching_alias is not None
            else protein_id
        )
        _render_combinatorial_designer(
            frame, protein_id, ROOT, selected_accession, structure_id
        )

    st.caption(DISCLAIMER)


def _render_protein_entry_page(prediction_page: Any) -> None:
    _apply_app_styles()
    st.markdown(
        """<div class="xynapse-hero"><div class="xynapse-kicker">Xynapse AI · Protein intelligence</div>
        <h1>Start with a protein</h1>
        <p>Enter a UniProt accession to open its predictions, biological context, and Lab Loop tools.</p></div>""",
        unsafe_allow_html=True,
    )
    st.subheader("Choose your protein")
    with st.form("protein_entry_form"):
        accession_text = st.text_input(
            "UniProt accession",
            value=str(st.session_state.get("selected_protein", "")),
            placeholder="For example, P60484",
            help="Enter a UniProt accession such as P60484.",
        )
        submitted = st.form_submit_button("Open protein workspace", type="primary", width="stretch")
    if submitted:
        accession = accession_text.strip().upper()
        if not re.fullmatch(r"[A-Z0-9]{6,10}", accession):
            st.error("Enter a UniProt accession using 6–10 letters and digits.")
        else:
            st.session_state["selected_protein"] = accession
            st.switch_page(prediction_page)

    st.markdown("### One accession, one focused workspace")
    feature_columns = st.columns(3)
    feature_content = (
        ("Prediction overview", "Review mutation-level stability and impact predictions."),
        ("Evidence and context", "Explore residue views, annotations, and assay evidence."),
        ("Lab Loop", "Move from candidate predictions to an iterative propose–measure workflow."),
    )
    for column, (title, description) in zip(feature_columns, feature_content):
        with column:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(description)
    st.caption("Computational predictions.")


def _render_lab_loop_workspace(start_page: Any) -> None:
    _apply_app_styles()
    protein_id = str(st.session_state.get("selected_protein", "")).strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{6,10}", protein_id):
        st.info("Start by entering a UniProt accession.")
        st.page_link(start_page, label="Choose a protein")
        return

    st.markdown(
        f"""<div class="xynapse-hero"><div class="xynapse-kicker">Xynapse AI · Lab Loop</div>
        <h1>Experimental planning</h1><p>Active protein: <strong>{protein_id}</strong> ·
        review predictions, prioritize variants, and iterate with measured results.</p></div>""",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("#### Active protein")
    st.sidebar.caption(protein_id)
    st.sidebar.page_link(start_page, label="Change protein")
    import_paths = (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1] / "src")
    for import_path in import_paths:
        resolved_import_path = str(import_path)
        if resolved_import_path not in sys.path:
            sys.path.insert(0, resolved_import_path)
    from loop_page import render_lab_loop

    render_lab_loop(st, ROOT, accession=protein_id, disclaimer=DISCLAIMER)


def main() -> None:
    st.set_page_config(
        page_title="Xynapse AI · Protein intelligence",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    prediction_page = st.Page(
        lambda: _render_prediction_workspace(start_page),
        title="Prediction workspace",
        url_path="predictions",
    )
    start_page = st.Page(
        lambda: _render_protein_entry_page(prediction_page),
        title="Choose protein",
        default=True,
        url_path="choose-protein",
    )
    lab_loop_page = st.Page(
        lambda: _render_lab_loop_workspace(start_page),
        title="Lab Loop",
        url_path="lab-loop",
    )
    st.navigation([start_page, prediction_page, lab_loop_page]).run()


if __name__ == "__main__":
    main()
