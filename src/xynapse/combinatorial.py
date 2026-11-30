"""Combinatorial mutation design from single-substitution predictions."""
from __future__ import annotations

from io import StringIO
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa


def extract_ca_coordinates(pdb_path: str | Path) -> dict[int, np.ndarray]:
    """Extract C-alpha coordinates from a PDB path or raw PDB text."""
    try:
        if isinstance(pdb_path, Path):
            if not pdb_path.is_file():
                return {}
            source = str(pdb_path)
        else:
            text = str(pdb_path)
            if text.lstrip().startswith(("HEADER", "ATOM  ", "MODEL ")) or "\n" in text:
                source = StringIO(text)
            else:
                path = Path(text)
                if not path.is_file():
                    return {}
                source = str(path)

        structure = PDBParser(QUIET=True).get_structure("protein", source)
        model = next(structure.get_models())
        chain = next(
            (candidate for candidate in model
             if any(is_aa(residue, standard=True) for residue in candidate)),
            None,
        )
        if chain is None:
            return {}
        return {
            int(residue.id[1]): np.asarray(residue["CA"].get_coord(), dtype=float)
            for residue in chain
            if is_aa(residue, standard=True) and "CA" in residue
        }
    except Exception:
        return {}


def design_non_clashing_combo(
    df_preds: pd.DataFrame,
    ca_coords: dict[int, np.ndarray],
    k_muts: int = 3,
    min_dist_angstrom: float = 8.0,
    max_p_impact: float = 0.5874781534295241,
    require_stabilizing: bool = True,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Greedily select low-impact single substitutions with separated C-alpha atoms."""
    result_columns = [*df_preds.columns, "variant", "min_neighbor_dist_angstrom"]
    empty = pd.DataFrame(columns=result_columns)
    summary = {
        "additive_ddg_kcal_mol": 0.0,
        "joint_low_impact_prob": 1.0,
        "min_pairwise_distance_angstrom": 0.0,
    }
    required = {"position", "wt", "mut", "ddg_pred", "p_impact"}
    if k_muts <= 0 or not ca_coords or not required.issubset(df_preds.columns):
        return empty, summary

    candidates = df_preds.copy()
    positions = pd.to_numeric(candidates["position"], errors="coerce")
    valid_positions = positions.notna() & positions.mod(1).eq(0)
    candidates = candidates.loc[valid_positions].copy()
    candidates["position"] = positions.loc[valid_positions].astype(int)
    candidates["ddg_pred"] = pd.to_numeric(candidates["ddg_pred"], errors="coerce")
    candidates["p_impact"] = pd.to_numeric(candidates["p_impact"], errors="coerce")
    candidates = candidates.loc[
        candidates["position"].isin(ca_coords)
        & candidates["ddg_pred"].notna()
        & candidates["p_impact"].notna()
    ]
    if require_stabilizing:
        candidates = candidates.loc[candidates["ddg_pred"] < 0.0]
    candidates = candidates.loc[candidates["p_impact"] <= max_p_impact]
    candidates = (
        candidates.sort_values(["ddg_pred", "p_impact"], ascending=[True, True])
        .drop_duplicates("position", keep="first")
        .reset_index(drop=True)
    )

    selected_rows: list[pd.Series] = []
    selected_positions: list[int] = []
    for _, candidate in candidates.iterrows():
        position = int(candidate["position"])
        if all(
            np.linalg.norm(ca_coords[position] - ca_coords[selected_position]) >= min_dist_angstrom
            for selected_position in selected_positions
        ):
            selected_rows.append(candidate)
            selected_positions.append(position)
            if len(selected_rows) == k_muts:
                break

    if not selected_rows:
        return empty, summary

    selected = pd.DataFrame(selected_rows).reset_index(drop=True)
    selected["variant"] = [
        f"{row.wt}{int(row.position)}{row.mut}"
        for row in selected.itertuples(index=False)
    ]
    pairwise_distances = [
        float(np.linalg.norm(ca_coords[left] - ca_coords[right]))
        for left, right in combinations(selected_positions, 2)
    ]
    selected["min_neighbor_dist_angstrom"] = [
        min(
            float(np.linalg.norm(ca_coords[position] - ca_coords[other]))
            for other in selected_positions
            if other != position
        ) if len(selected_positions) > 1 else float("nan")
        for position in selected_positions
    ]
    summary = {
        "additive_ddg_kcal_mol": float(selected["ddg_pred"].sum()),
        "joint_low_impact_prob": float(
            np.prod(1.0 - selected["p_impact"].clip(0.0, 1.0).to_numpy())
        ),
        "min_pairwise_distance_angstrom": min(pairwise_distances) if pairwise_distances else 0.0,
    }
    return selected, summary
