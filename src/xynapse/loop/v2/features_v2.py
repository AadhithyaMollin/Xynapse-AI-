"""Label-free v2 feature construction and correlated position effects."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Any

import numpy as np
import pandas as pd

from xynapse.loop.columns import MUTATION_KEY_COLUMNS, TIER1_FEATURE_COLUMNS
from xynapse.schema import AA


_LOGGER = logging.getLogger(__name__)


class V2FeatureError(ValueError):
    """Raised when a v2 pool cannot be represented without ambiguity."""


_RESIDUAL_NUMERIC = tuple(
    name for name in TIER1_FEATURE_COLUMNS
    if name not in {"esm_llr", "wt", "mut"}
)


@dataclass(frozen=True, slots=True)
class PositionDesign:
    matrix: np.ndarray
    positions: tuple[int, ...]
    covariance: np.ndarray
    cholesky: np.ndarray
    ell: int
    jitter: float


@dataclass(frozen=True, slots=True)
class FeatureMatrices:
    X: np.ndarray
    feature_names: tuple[str, ...]
    anchor_indices: tuple[int, ...]
    residual_indices: tuple[int, ...]
    positions: np.ndarray
    row_keys: tuple[tuple[str, int, str, str], ...]
    means: np.ndarray
    scales: np.ndarray
    imputed_counts: dict[str, int]
    all_nan_columns: tuple[str, ...]
    constant_columns: tuple[str, ...]
    track: str


def _numeric_column(frame: pd.DataFrame, name: str) -> np.ndarray:
    try:
        values = pd.to_numeric(frame[name], errors="raise").to_numpy(dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise V2FeatureError(f"feature column {name!r} must be numeric: {exc}") from exc
    invalid = np.flatnonzero(np.isinf(values))
    if invalid.size:
        raise V2FeatureError(f"feature column {name!r} is infinite at row {int(invalid[0])}")
    return values


def _impute_numeric(
    values: np.ndarray,
    output_name: str,
    imputed_counts: dict[str, int],
    all_nan_columns: list[str],
) -> np.ndarray:
    result = values.copy()
    missing = np.isnan(result)
    imputed_counts[output_name] = int(missing.sum())
    if missing.all():
        median = 0.0
        all_nan_columns.append(output_name)
    elif missing.any():
        median = float(np.median(result[~missing]))
    else:
        median = 0.0
    if missing.any():
        result[missing] = median
    return result


def _canonical_row_order(frame: pd.DataFrame) -> np.ndarray:
    keys: list[tuple[str, int, str, str]] = []
    for row_number, row in enumerate(frame.loc[:, list(MUTATION_KEY_COLUMNS)].itertuples(index=False, name=None)):
        protein, position, wt, mutant = row
        if not isinstance(position, (int, np.integer)) or isinstance(position, (bool, np.bool_)):
            raise V2FeatureError(f"row {row_number}: mutation position must be an integer, got {position!r}")
        if int(position) < 1:
            raise V2FeatureError(f"row {row_number}: mutation position must be one-based and positive")
        keys.append((str(protein), int(position), str(wt), str(mutant)))
    return np.asarray(sorted(range(len(keys)), key=keys.__getitem__), dtype=np.int64)


def _validate_pool(pool: pd.DataFrame, track: str) -> tuple[np.ndarray, tuple[tuple[str, int, str, str], ...]]:
    if not isinstance(pool, pd.DataFrame):
        raise V2FeatureError(f"candidate pool must be a DataFrame, got {type(pool).__name__}")
    if pool.empty:
        raise V2FeatureError("candidate pool is empty")
    required = list(MUTATION_KEY_COLUMNS) + list(TIER1_FEATURE_COLUMNS)
    if track == "F":
        required.extend(("ddg_pred", "p_impact"))
    missing = [name for name in required if name not in pool.columns]
    if missing:
        raise V2FeatureError(f"candidate pool is missing required columns {missing}")
    duplicates = pool.duplicated(list(MUTATION_KEY_COLUMNS), keep=False)
    if duplicates.any():
        first = pool.loc[duplicates, list(MUTATION_KEY_COLUMNS)].iloc[0].to_dict()
        raise V2FeatureError(f"candidate pool contains duplicate mutation key {first}")
    if pool["protein_id"].astype(str).nunique() != 1:
        raise V2FeatureError("candidate pool must contain exactly one protein")

    order = _canonical_row_order(pool)
    keys = tuple(
        (
            str(protein), int(position), str(wt), str(mutant)
        )
        for protein, position, wt, mutant in pool.loc[:, list(MUTATION_KEY_COLUMNS)].itertuples(index=False, name=None)
    )
    position_wt: dict[int, str] = {}
    for row_number, (position, wt, mutant) in enumerate(
        pool.loc[:, ["position", "wt", "mut"]].itertuples(index=False, name=None)
    ):
        pos = int(position)
        if wt not in AA or mutant not in AA:
            raise V2FeatureError(f"row {row_number}: non-canonical wild-type or mutant residue {wt!r}>{mutant!r}")
        if wt == mutant:
            raise V2FeatureError(f"row {row_number}: wild type and mutant residues are identical")
        previous = position_wt.setdefault(pos, str(wt))
        if previous != str(wt):
            raise V2FeatureError(f"position {pos}: candidate rows have conflicting wild-type residues")
    return order, keys


def build_feature_matrices(pool: pd.DataFrame, *, track: str = "L", logit_clip: float = 1e-6) -> FeatureMatrices:
    """Build pool-standardized Track L or exploratory Track F features.

    Track L contains `esm_llr` as its sole anchor and the label-free Tier-1
    residuals. Frozen-model outputs are ignored even when present in `pool`.
    Track F requires `ddg_pred` and `p_impact` and places them with `esm_llr`
    in the anchor group.
    """
    if track not in {"L", "F"}:
        raise V2FeatureError("track must be 'L' or 'F'")
    if isinstance(logit_clip, bool) or not isinstance(logit_clip, (int, float)):
        raise V2FeatureError("logit_clip must be finite and in (0, 0.5)")
    clip = float(logit_clip)
    if not math.isfinite(clip) or not 0.0 < clip < 0.5:
        raise V2FeatureError("logit_clip must be finite and in (0, 0.5)")
    order, row_keys = _validate_pool(pool, track)
    anchors = ["esm_llr"] if track == "L" else ["ddg_pred", "logit_p_impact", "esm_llr"]
    raw_columns: list[np.ndarray] = []
    names: list[str] = []
    imputed_counts: dict[str, int] = {}
    all_nan_columns: list[str] = []

    for name in anchors:
        if name == "logit_p_impact":
            probability = _impute_numeric(
                _numeric_column(pool, "p_impact"), name, imputed_counts, all_nan_columns
            )
            probability = np.clip(probability, clip, 1.0 - clip)
            values = np.log(probability) - np.log1p(-probability)
        else:
            values = _impute_numeric(
                _numeric_column(pool, name), name, imputed_counts, all_nan_columns
            )
        raw_columns.append(values)
        names.append(name)

    for name in _RESIDUAL_NUMERIC:
        raw_columns.append(
            _impute_numeric(_numeric_column(pool, name), name, imputed_counts, all_nan_columns)
        )
        names.append(name)

    for category in ("wt", "mut"):
        values = pool[category].astype(str).to_numpy()
        invalid = sorted(set(values) - set(AA))
        if invalid:
            raise V2FeatureError(f"categorical feature {category!r} contains non-canonical residues {invalid}")
        for amino_acid in AA:
            raw_columns.append((values == amino_acid).astype(np.float64))
            names.append(f"{category}={amino_acid}")

    raw = np.column_stack(raw_columns).astype(np.float64, copy=False)
    if not np.isfinite(raw).all():
        row, column = np.argwhere(~np.isfinite(raw))[0]
        raise V2FeatureError(f"raw feature matrix is non-finite at row {row}, column {names[column]!r}")
    canonical = raw[order]
    means = np.mean(canonical, axis=0, dtype=np.float64)
    scales = np.std(canonical, axis=0, ddof=0, dtype=np.float64)
    constant = scales <= np.finfo(np.float64).eps
    scales[constant] = 1.0
    standardized = (raw - means) / scales
    if not np.isfinite(standardized).all():
        row, column = np.argwhere(~np.isfinite(standardized))[0]
        raise V2FeatureError(f"standardized feature matrix is non-finite at row {row}, column {names[column]!r}")
    positions = pd.to_numeric(pool["position"], errors="raise").to_numpy(dtype=np.int64)
    anchor_indices = tuple(range(len(anchors)))
    residual_indices = tuple(range(len(anchors), len(names)))
    return FeatureMatrices(
        X=standardized,
        feature_names=tuple(names),
        anchor_indices=anchor_indices,
        residual_indices=residual_indices,
        positions=positions,
        row_keys=row_keys,
        means=means,
        scales=scales,
        imputed_counts=imputed_counts,
        all_nan_columns=tuple(all_nan_columns),
        constant_columns=tuple(name for name, is_constant in zip(names, constant) if is_constant),
        track=track,
    )


def build_position_design(positions: Any, *, ell: int) -> PositionDesign:
    """Return `Pos_onehot @ chol(K + 1e-8 I)` for assay-specific effects."""
    if type(ell) is not int or ell < 0:
        raise V2FeatureError("ell must be a non-negative integer")
    try:
        raw = np.asarray(positions)
    except (TypeError, ValueError, OverflowError) as exc:
        raise V2FeatureError(f"positions must be a numeric vector: {exc}") from exc
    if raw.ndim != 1 or raw.size == 0:
        raise V2FeatureError(f"positions must be a non-empty vector, got shape {raw.shape}")
    if not np.issubdtype(raw.dtype, np.integer) or np.issubdtype(raw.dtype, np.bool_):
        raise V2FeatureError("positions must contain finite positive integers")
    numeric = raw.astype(np.int64)
    if np.any(numeric < 1):
        raise V2FeatureError("positions must use positive one-based numbering")
    unique = tuple(int(value) for value in np.unique(numeric))
    distances = np.abs(np.subtract.outer(np.asarray(unique), np.asarray(unique))).astype(np.float64)
    covariance = np.eye(len(unique), dtype=np.float64) if ell == 0 else np.exp(-distances / float(ell))
    jitter = 1e-8
    identity = np.eye(len(unique), dtype=np.float64)
    while True:
        try:
            cholesky = np.linalg.cholesky(covariance + jitter * identity)
            break
        except np.linalg.LinAlgError:
            jitter *= 10.0
            if jitter > 1e-2:
                raise V2FeatureError(f"position covariance remained non-positive-definite after jitter {jitter:g}")
    _LOGGER.info("position covariance Cholesky used jitter=%g for ell=%d positions=%d", jitter, ell, len(unique))
    index_by_position = {position: index for index, position in enumerate(unique)}
    one_hot = np.zeros((numeric.size, len(unique)), dtype=np.float64)
    one_hot[np.arange(numeric.size), [index_by_position[int(position)] for position in numeric]] = 1.0
    return PositionDesign(
        matrix=one_hot @ cholesky,
        positions=unique,
        covariance=covariance,
        cholesky=cholesky,
        ell=ell,
        jitter=jitter,
    )
