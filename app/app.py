"""Single Streamlit dashboard for Xynapse AI mutation analyses."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, cast

import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit.components.v1 import html as st_html

ROOT = Path(os.environ.get("XYNAPSE_PROJECT_ROOT", Path(__file__).resolve().parents[1])).expanduser()
DISCLAIMER = "Predictions are computational hypotheses, not experimental findings or clinical diagnoses."
ALPHAFOLD_HOST = "alphafold.ebi.ac.uk"
BIO2_RELEASE = Path("releases/BIO2_PTEN_v1")
BIO2_PREDICTIONS = "PTEN_BIO2_mechanism_extension_confidence_corrected.parquet"
REQUIRED_COLUMNS = {
    "protein_id", "position", "wt", "mut", "ddg_pred", "p_impact", "rank_class",
    "mechanism_flags", "evidence_text", "confidence", "ddg_confidence", "tier", "esm_model",
}
DEFAULT_THRESHOLDS = {"ddg_damaging": 0.676349007871, "p_impact_high": 0.58747815343}
PROTEIN_CATALOG = {
    "P60484": {"name": "PTEN", "length": 403},
    "P04637": {"name": "TP53", "length": 393},
}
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


def discover_prediction_sources(project_root: Path = ROOT) -> dict[str, tuple[Path, str, bool]]:
    """Return available prediction tables, newest release first, with an explicit demo flag."""
    sources: dict[str, tuple[Path, str, bool]] = {}
    custom_dir = os.environ.get("XYNAPSE_DATA_DIR")
    if custom_dir:
        custom_path = Path(custom_dir).expanduser() / "predictions.parquet"
        if custom_path.is_file():
            sources[f"Custom predictions · {custom_path.parent.name}"] = (
                custom_path, "User-selected prediction output", False
            )

    release_path = project_root / BIO2_RELEASE / BIO2_PREDICTIONS
    if release_path.is_file():
        sources["BIO-2 PTEN · confidence-corrected release"] = (
            release_path,
            "7,657 PTEN substitutions with structural, evolutionary, domain, region, and mechanism evidence",
            False,
        )

    local_path = project_root / "data/processed/predictions.parquet"
    if local_path.is_file() and all(local_path.resolve() != row[0].resolve() for row in sources.values()):
        sources["Local predictions · data/processed"] = (
            local_path, "Locally generated prediction output", False
        )

    demo_path = project_root / "demo_data/predictions.parquet"
    if demo_path.is_file() and all(demo_path.resolve() != row[0].resolve() for row in sources.values()):
        sources["Case-study preview · DEMO - NOT REAL"] = (
            demo_path, "Tracked PTEN and TP53 preview data; not a fresh production run", True
        )
    return sources


def resolve_data_dir(project_root: Path = ROOT) -> Path:
    """Resolve the explicit local override, processed output, or labelled demo fallback."""
    requested = Path(os.environ.get("XYNAPSE_DATA_DIR", project_root / "data/processed")).expanduser()
    if (requested / "predictions.parquet").is_file():
        return requested
    demo = project_root / "demo_data"
    if (demo / "predictions.parquet").is_file():
        return demo
    return requested


@st.cache_data(show_spinner=False)
def load_predictions(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_prediction_bundle(path: str) -> pd.DataFrame:
    """Load predictions and join same-run Tier-1 feature data when it is available."""
    predictions = load_predictions(path)
    feature_path = Path(path).parent / "features_tier1.parquet"
    if not feature_path.is_file():
        return predictions
    features = load_predictions(str(feature_path))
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


def load_pipeline_summary(prediction_path: Path) -> dict[str, Any] | None:
    summary_path = prediction_path.parent / "pipeline_summary.json"
    if not summary_path.is_file():
        return None
    try:
        value = json.loads(summary_path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def load_protein_metadata(project_root: Path, protein_id: str) -> dict[str, Any]:
    """Read locally available verified protein metadata without requiring raw tables in Git."""
    for relative in (Path("data/processed/proteins.parquet"), Path("data/interim/train_proteins.parquet")):
        path = project_root / relative
        if not path.is_file():
            continue
        try:
            proteins = load_predictions(str(path))
        except Exception:
            continue
        if "protein_id" in proteins:
            match = proteins.loc[proteins["protein_id"].astype(str).eq(protein_id)]
            if match.empty and "uniprot_id" in proteins:
                match = proteins.loc[proteins["uniprot_id"].fillna("").astype(str).eq(protein_id)]
            if not match.empty:
                return match.iloc[0].to_dict()
    return {}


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
    if path.is_file():
        try:
            thresholds = json.loads(path.read_text(encoding="utf-8")).get("thresholds", {})
            return {
                "ddg_damaging": float(thresholds.get("ddg_damaging", DEFAULT_THRESHOLDS["ddg_damaging"])),
                "p_impact_high": float(thresholds.get("p_impact_high", DEFAULT_THRESHOLDS["p_impact_high"])),
            }
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return DEFAULT_THRESHOLDS.copy()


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


def _render_structure(pdb_text: str, frame: pd.DataFrame, metric: str) -> None:
    import py3Dmol

    colored, minimum, maximum = color_pdb_by_residue(pdb_text, frame, metric)
    view = py3Dmol.view(width=900, height=520)
    view.addModel(colored, "pdb")
    view.setStyle({"cartoon": {"colorscheme": {
        "prop": "b", "gradient": "roygb", "min": minimum, "max": maximum,
    }}})
    view.zoomTo()
    st_html(view._make_html(), height=540, scrolling=False)
    st.caption(f"Display-only B-factor coloring · {metric}: {minimum:.3f} to {maximum:.3f}")


def _render_overview(frame: pd.DataFrame, protein_id: str, source_label: str, source_description: str,
                     thresholds: dict[str, float], pipeline_summary: dict[str, Any] | None,
                     protein_metadata: dict[str, Any]) -> None:
    counts = prediction_counts(frame, thresholds)
    profile = PROTEIN_CATALOG.get(protein_id, {})
    protein_name = str(protein_metadata.get("protein_name") or profile.get("name") or protein_id)
    sequence = protein_metadata.get("sequence")
    sequence_length = profile.get("length")
    if isinstance(sequence, str) and sequence:
        sequence_length = len(sequence)
    if sequence_length is None and pipeline_summary and pipeline_summary.get("protein_id") == protein_id:
        sequence_length = pipeline_summary.get("sequence_length")
    unique_mutations = int(frame[["position", "wt", "mut"]].drop_duplicates().shape[0])
    st.subheader(f"{protein_name} · {protein_id}")
    st.caption(f"**Dataset:** {source_label} · {source_description}")
    profile_columns = st.columns(5)
    profile_values = [
        ("UniProt accession", protein_id),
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
                st.caption("Sequence from the locally available verified protein table.")
                st.code(sequence, language=None)
        else:
            st.caption("No full sequence record is bundled with this release. Accession, residue coverage, mutation rows, and model provenance are shown here and in the selected prediction table.")
        if pipeline_summary:
            st.markdown("**Pipeline run summary**")
            st.json(pipeline_summary)
    columns = st.columns(6)
    metrics = [
        ("Substitutions", f"{counts['mutations']:,}"),
        ("Proteins", f"{counts['proteins']:,}"),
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

    st.info("A high score or mechanism hint is a computational hypothesis. It is not experimental validation or a clinical call.")


def _render_mutation_explorer(frame: pd.DataFrame, protein_id: str, project_root: Path,
                              thresholds: dict[str, float]) -> None:
    st.subheader(f"Mutation explorer · {protein_id}")
    st.caption("Filter by residue, model class, confidence, and evidence; download the filtered rows for review.")
    classes = sorted(frame["rank_class"].dropna().astype(str).unique())
    class_filter = st.multiselect("Prediction class", classes, default=[], key="explorer_class")
    confidence_values = sorted(frame["confidence"].dropna().astype(str).unique())
    confidence_filter = st.multiselect("Function confidence", confidence_values, default=[], key="explorer_confidence")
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
    if confidence_filter:
        filtered = filtered.loc[filtered["confidence"].astype(str).isin(confidence_filter)]
    filtered = filtered.loc[pd.to_numeric(filtered["p_impact"], errors="coerce").ge(minimum_impact)]
    st.caption(f"Showing **{len(filtered):,}** of **{len(frame):,}** substitutions for {protein_id}.")

    preferred = [
        "position", "wt", "mut", "ddg_pred", "p_impact", "rank_class", "confidence", "ddg_confidence",
        "mechanism_flags", "bio2_context", "bio2_mechanism_hypotheses", "bio2_evidence_quality",
        "domain_annotations", "region_annotations", "motif_annotations", "plddt", "rsasa",
        "n_contacts_8A", "n_eff", "evidence_text",
    ]
    shown = [column for column in preferred if column in filtered]
    show_all_columns = st.checkbox("Show every available protein, mutation, feature, and evidence field", value=False, key="show_all_fields")
    st.dataframe(filtered if show_all_columns else filtered[shown], width="stretch", hide_index=True)
    st.caption(f"Displaying {len(filtered.columns) if show_all_columns else len(shown)} of {len(filtered.columns)} available columns. CSV export always includes every available field.")
    st.download_button(
        "Download filtered mutations with all fields (CSV)", data=csv_bytes(filtered),
        file_name=f"{protein_id}_filtered_mutations.csv", mime="text/csv", key="mutation_csv",
    )

    heatmap_metrics = [column for column in ("ddg_pred", "p_impact", "esm_llr") if column in frame]
    if heatmap_metrics:
        metric = st.selectbox("Heatmap metric", heatmap_metrics, key="explorer_heatmap_metric")
        matrix = frame.pivot(index="mut", columns="position", values=metric).sort_index()
        fig = px.imshow(
            matrix, aspect="auto", origin="lower", labels={"x": "Residue position", "y": "Mutant amino acid", "color": metric},
            color_continuous_scale="RdBu_r", title=f"{protein_id} · {metric} across substitutions",
        )
        st.plotly_chart(fig, width="stretch")

    if st.checkbox("Load optional AlphaFold 3D view (network request)", value=False):
        pdb_text, error = load_alpha_fold_pdb(protein_id, project_root / "data/raw/alphafold")
        if error:
            st.warning(error)
        elif pdb_text:
            structure_metric = st.selectbox(
                "Color structure by per-residue mean", [column for column in ("p_impact", "ddg_pred", "esm_llr") if column in frame],
                key="structure_metric",
            )
            _render_structure(pdb_text, frame, structure_metric)


def _render_bio2(project_root: Path, thresholds: dict[str, float],
                 release_integrity: tuple[bool, list[str]] | None = None) -> None:
    st.subheader("BIO-2 · PTEN integrated mutation analysis")
    st.caption("7,657 single-substitution hypotheses with structural, evolutionary, domain, region, and mechanism context.")
    release_dir = project_root / BIO2_RELEASE
    prediction_path = release_dir / BIO2_PREDICTIONS
    if not prediction_path.is_file():
        st.warning("The BIO-2 PTEN release table is not present in this checkout.")
        return

    manifest_ok, problems = release_integrity or verify_bio2_release(project_root)
    if manifest_ok:
        st.success("BIO-2 release files match the checked-in SHA-256 and size manifest.")
    else:
        st.error("BIO-2 release integrity check failed: " + "; ".join(problems))

    bio2 = load_prediction_bundle(str(prediction_path))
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

    st.markdown("#### Confidence-corrected evidence table")
    st.caption("Use the Mutation explorer tab for filters; download the complete release table below.")
    st.download_button(
        "Download complete BIO-2 confidence-corrected table (CSV)", data=csv_bytes(bio2),
        file_name="PTEN_BIO2_confidence_corrected.csv", mime="text/csv", key="bio2_full_csv",
    )
    report_path = release_dir / "PTEN_Xynapse_Mutation_Interpretation_Report.md"
    if report_path.is_file():
        with st.expander("Read the complete BIO-2 interpretation report", expanded=False):
            st.markdown(load_markdown(str(report_path)))


def _render_bio1(project_root: Path) -> None:
    st.subheader("BIO-1 · assay review and biological evidence")
    st.warning("PTEN assay-label direction remains provisional. BIO-1 comparisons are evidence reviews, not independent model retraining or experimental validation.")
    st.info("The BIO-1 final report is a historical analysis snapshot. Its note that frozen model binaries were unavailable predates the model bundle now committed under `models/esm2_t12_35M_handoff/`.")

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
    st.subheader("Reports, methods, and limitations")
    available = {label: project_root / path for label, path in REPORTS.items() if (project_root / path).is_file()}
    limitations = project_root / "docs/limitations.md"
    if limitations.is_file():
        available["Model limitations"] = limitations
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


def main() -> None:
    st.set_page_config(page_title="Xynapse AI · Mutation Intelligence", layout="wide", initial_sidebar_state="expanded")
    st.markdown(
        """<style>
        .block-container {max-width: 1500px; padding-top: 1.25rem; padding-bottom: 3rem;}
        .hero {padding: 1.35rem 1.6rem; border-radius: 18px; margin-bottom: 1rem;
               background: linear-gradient(120deg, rgba(22,101,91,.20), rgba(37,99,235,.12));
               border: 1px solid rgba(128,128,128,.25);}
        .hero-kicker {text-transform: uppercase; letter-spacing: .14em; font-size: .75rem; opacity: .75; margin-bottom: .35rem;}
        .hero h1 {margin: 0; font-size: 2.25rem;}
        .hero p {margin: .55rem 0 0 0; max-width: 76ch; opacity: .86;}
        </style>
        <div class="hero"><div class="hero-kicker">Xynapse AI · BIO-1 + BIO-2</div>
        <h1>Mutation intelligence workspace</h1>
        <p>Explore predictions, assay context, structural and evolutionary evidence, and release reports in one place.</p></div>""",
        unsafe_allow_html=True,
    )
    workspace = st.radio(
        "Workspace", ("Prediction Workspace", "Lab Loop"), horizontal=True, key="main_workspace"
    )
    if workspace == "Lab Loop":
        for import_root in (ROOT, ROOT / "src"):
            resolved_import_root = str(import_root)
            if resolved_import_root not in sys.path:
                sys.path.insert(0, resolved_import_root)
        from app.loop_page import render_lab_loop

        render_lab_loop(st, ROOT, disclaimer=DISCLAIMER)
        return

    st.warning(DISCLAIMER)

    sources = discover_prediction_sources(ROOT)
    if not sources:
        st.error("No predictions.parquet is available. Add a BIO-2 release, local prediction output, or demo bundle.")
        st.caption("A custom output directory can be selected with XYNAPSE_DATA_DIR.")
        return

    st.sidebar.title("Workspace")
    source_labels = list(sources)
    selected_source = st.sidebar.selectbox("Prediction dataset", source_labels, index=0)
    source_path, source_description, is_demo = sources[selected_source]
    st.sidebar.caption(source_description)
    if is_demo:
        st.sidebar.error("DEMO - NOT REAL")
    else:
        st.sidebar.success("Computed prediction dataset")

    try:
        all_predictions = load_prediction_bundle(str(source_path))
    except Exception as exc:
        st.error(f"Could not load prediction table: {exc}")
        return
    missing = sorted(REQUIRED_COLUMNS - set(all_predictions.columns))
    if missing:
        st.error(f"Selected prediction table is missing required columns: {missing}")
        return

    protein_ids = sorted(all_predictions["protein_id"].astype(str).unique().tolist())
    preferred = "P60484" if "P60484" in protein_ids else protein_ids[0]
    protein_id = st.sidebar.selectbox("Protein", protein_ids, index=protein_ids.index(preferred))
    frame = all_predictions.loc[all_predictions["protein_id"].astype(str).eq(protein_id)].copy()
    thresholds = load_thresholds(ROOT)
    bio2_integrity = verify_bio2_release(ROOT)
    model_names = sorted(frame["esm_model"].dropna().astype(str).unique())
    tiers = sorted(frame["tier"].dropna().astype(str).unique())
    st.sidebar.caption(f"{len(frame):,} substitutions · {', '.join(tiers)} · {', '.join(model_names)}")

    if source_path == ROOT / BIO2_RELEASE / BIO2_PREDICTIONS:
        valid, problems = bio2_integrity
        if valid:
            st.sidebar.caption("BIO-2 release checksums: verified")
        else:
            st.sidebar.warning("BIO-2 integrity warning · " + "; ".join(problems))

    overview_tab, explorer_tab, bio2_tab, bio1_tab, reports_tab = st.tabs([
        "Overview", "Mutation explorer", "BIO-2 · PTEN", "BIO-1 · Evidence", "Reports & methods",
    ])
    pipeline_summary = load_pipeline_summary(source_path)
    protein_metadata = load_protein_metadata(ROOT, protein_id)
    with overview_tab:
        _render_overview(frame, protein_id, selected_source, source_description, thresholds, pipeline_summary, protein_metadata)
        st.markdown("#### What this workspace includes")
        status_cols = st.columns(3)
        status_cols[0].info("**Variant predictions**\n\nStability ΔΔG, function-impact probability, confidence, classes, and mechanism hints.")
        status_cols[1].info("**Biological context**\n\nBIO-2 structural, evolutionary, domain, region, and evidence-rule annotations for PTEN.")
        status_cols[2].info("**Audit trail**\n\nBIO-1 assay direction, performance, functional-site overlap, validation tables, and reports.")

    with explorer_tab:
        _render_mutation_explorer(frame, protein_id, ROOT, thresholds)

    with bio2_tab:
        _render_bio2(ROOT, thresholds, bio2_integrity)

    with bio1_tab:
        _render_bio1(ROOT)

    with reports_tab:
        _render_reports(ROOT)


if __name__ == "__main__":
    main()
